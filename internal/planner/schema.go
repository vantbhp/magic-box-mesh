// SPDX-License-Identifier: Apache-2.0

// Package planner defines the canonical mesh.yaml v1 schema, verified multi-vendor
// hardware catalog, network classification guards, strict YAML loader, physical
// topology validator (MESH-GUARD-01..10), and deterministic topology planner.
package planner

import "net/netip"

// Canonical schema version and default sizing constants.
const (
	CanonicalAPIVersion                = "magic-box-mesh/v1"
	CanonicalNodeFragmentVersion       = "magic-box-node/v1"
	CanonicalKind                      = "MeshConfig"
	MaxConfigFileBytes           int64 = 2 * 1024 * 1024  // 2 MiB hard YAML cap
	DefaultMaxBodyBytes          int64 = 16 * 1024 * 1024 // 16 MiB (16777216) founder-locked default
	MinMaxBodyBytes              int64 = 1024
	DefaultMaxScrapeBody         int64 = 4 * 1024 * 1024 // 4 MiB scrape cap
)

// Vendor identifies an accelerator silicon family.
type Vendor string

const (
	VendorNVIDIA       Vendor = "nvidia"
	VendorAMD          Vendor = "amd"
	VendorAWSNeuron    Vendor = "aws_neuron"
	VendorGoogleTPU    Vendor = "google_tpu"
	VendorAppleSilicon Vendor = "apple_silicon"
	VendorEdgeGeneric  Vendor = "edge_generic"
)

// HypervisorKind identifies the sibling bare-metal accelerator hypervisor controlling a node.
type HypervisorKind string

const (
	HypervisorCUDA HypervisorKind = "cuda-magic-box"
	HypervisorROCm HypervisorKind = "rocm-magic-box"
	HypervisorNKI  HypervisorKind = "nki-magic-box"
	HypervisorTPU  HypervisorKind = "tpu-magic-box"
	HypervisorEdge HypervisorKind = "edge-magic-box"
)

// NetworkMode selects the mesh overlay / bind topology.
type NetworkMode string

const (
	NetworkTailscale    NetworkMode = "tailscale"
	NetworkWireGuard    NetworkMode = "wireguard"
	NetworkLANPrivate   NetworkMode = "lan_private"
	NetworkLoopbackMock NetworkMode = "loopback_mock"
)

// SLATier classifies latency/cost priority tiers for routing weight overrides.
type SLATier string

const (
	SLARealtime SLATier = "realtime"
	SLAStandard SLATier = "standard"
	SLABatch    SLATier = "batch"
)

// CostTier classifies ordinal compute pricing tiers without fabricating hourly rates.
type CostTier string

const (
	CostSpotBurst CostTier = "spot_burst"
	CostEconomy   CostTier = "economy"
	CostWorkhorse CostTier = "workhorse"
	CostFlagship  CostTier = "flagship"
)

// QuantFormat identifies weight quantization formats validated against silicon capabilities.
type QuantFormat string

const (
	QuantNVFP4    QuantFormat = "nvfp4"
	QuantMXFP4    QuantFormat = "mxfp4"
	QuantMXFP8    QuantFormat = "mxfp8"
	QuantFP8E4M3  QuantFormat = "fp8_e4m3"
	QuantFP8FNUZ  QuantFormat = "fp8_fnuz"
	QuantFP8OCP   QuantFormat = "fp8_ocp"
	QuantAWQINT4  QuantFormat = "awq_int4"
	QuantBF16     QuantFormat = "bf16"
	QuantFP16     QuantFormat = "fp16"
	QuantGGUFQ4KM QuantFormat = "gguf_q4_k_m"
	QuantGGUFQ80  QuantFormat = "gguf_q8_0"
	QuantMLX4Bit  QuantFormat = "mlx_4bit"
)

// PatchMode maps directly to sibling hypervisor USE_PATCH=0 (vanilla) vs USE_PATCH=1 (surgical).
type PatchMode string

const (
	PatchVanilla  PatchMode = "vanilla"
	PatchSurgical PatchMode = "surgical"
)

// TelemetryAdapter identifies the Prometheus exposition adapter for a slice.
type TelemetryAdapter string

const (
	AdapterSGLang      TelemetryAdapter = "sglang_prometheus"
	AdapterVLLM        TelemetryAdapter = "vllm_prometheus"
	AdapterVLLMNeuron  TelemetryAdapter = "vllm_neuron_prometheus"
	AdapterNKIGateway  TelemetryAdapter = "nki_gateway_prometheus"
	AdapterLlamaCpp    TelemetryAdapter = "llamacpp_prometheus"
	AdapterGeneric     TelemetryAdapter = "generic_prometheus"
	AdapterPassiveOnly TelemetryAdapter = "passive_only"
)

// RecoveryRole classifies a pool's live recovery failover tier.
type RecoveryRole string

const (
	RecoveryRolePrimary        RecoveryRole = "primary"
	RecoveryRoleStandbyDR      RecoveryRole = "standby_dr"
	RecoveryRoleEdgeAutonomous RecoveryRole = "edge_autonomous"
)

// ResidencyPolicy declares the planned GPU/host-RAM residency state for a slice.
type ResidencyPolicy string

const (
	ResidencyActive        ResidencyPolicy = "active"
	ResidencyWarmStandbyL1 ResidencyPolicy = "warm_standby_l1"
	ResidencyColdStandbyL2 ResidencyPolicy = "cold_standby_l2"
)

// SleepBackend identifies the engine-native GPU memory sleep/offload backend.
type SleepBackend string

const (
	SleepBackendVLLM   SleepBackend = "vllm_sleep"
	SleepBackendSGLang SleepBackend = "sglang_memory_saver"
	SleepBackendNone   SleepBackend = "none"
)

// SleepModeConfig configures bare-metal GPU sleep/wake controls for a slice.
type SleepModeConfig struct {
	Enabled      bool         `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	Backend      SleepBackend `yaml:"backend,omitempty" json:"backend,omitempty"`
	DefaultLevel int          `yaml:"default_level,omitempty" json:"default_level,omitempty"`
	AdminKeyEnv  string       `yaml:"admin_key_env,omitempty" json:"admin_key_env,omitempty"`
}

// PriorityLaneBudget scales effective KV, queue, and prefill admission caps for an SLA tier.
type PriorityLaneBudget struct {
	KVCapRatio      float64 `yaml:"kv_cap_ratio,omitempty" json:"kv_cap_ratio,omitempty"`
	QueueCapRatio   float64 `yaml:"queue_cap_ratio,omitempty" json:"queue_cap_ratio,omitempty"`
	PrefillCapRatio float64 `yaml:"prefill_cap_ratio,omitempty" json:"prefill_cap_ratio,omitempty"`
}

// PriorityLanesConfig configures per-SLA priority lane QoS cap scaling (realtime > standard > batch).
type PriorityLanesConfig struct {
	Enabled  bool                `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	Realtime *PriorityLaneBudget `yaml:"realtime,omitempty" json:"realtime,omitempty"`
	Standard *PriorityLaneBudget `yaml:"standard,omitempty" json:"standard,omitempty"`
	Batch    *PriorityLaneBudget `yaml:"batch,omitempty" json:"batch,omitempty"`
}

// CanaryMode controls traffic splitting and/or asynchronous shadow mirroring.
type CanaryMode string

const (
	CanarySplit          CanaryMode = "split"
	CanaryShadow         CanaryMode = "shadow"
	CanarySplitAndShadow CanaryMode = "split_and_shadow"
)

// Severity classifies diagnostic guard outcomes.
type Severity string

const (
	SeverityError Severity = "ERROR"
	SeverityWarn  Severity = "WARN"
	SeverityInfo  Severity = "INFO"
)

// AddrClass categorizes a parsed listen address for private/public bind isolation.
type AddrClass string

const (
	AddrClassLoopback       AddrClass = "loopback"
	AddrClassTailscaleCGNAT AddrClass = "tailscale_cgnat"
	AddrClassTailscaleULA   AddrClass = "tailscale_ula"
	AddrClassRFC1918        AddrClass = "rfc1918"
	AddrClassPrivateULA     AddrClass = "private_ula"
	AddrClassLinkLocal      AddrClass = "link_local"
	AddrClassWildcardPublic AddrClass = "wildcard_public"
	AddrClassPublicRoutable AddrClass = "public_routable"
)

// IsPrivate returns true if the address class is a private/loopback bind surface.
func (c AddrClass) IsPrivate() bool {
	switch c {
	case AddrClassLoopback,
		AddrClassTailscaleCGNAT,
		AddrClassTailscaleULA,
		AddrClassRFC1918,
		AddrClassPrivateULA:
		return true
	default:
		return false
	}
}

// AddrClassification holds the normalized parse result of a host:port listen address.
type AddrClassification struct {
	Raw   string     `json:"raw"`
	Host  string     `json:"host"`
	Port  int        `json:"port"`
	IP    netip.Addr `json:"-"`
	Class AddrClass  `json:"class"`
}

// MeshConfig is the root wire schema for apiVersion: magic-box-mesh/v1.
type MeshConfig struct {
	APIVersion     string               `yaml:"apiVersion" json:"apiVersion"`
	Kind           string               `yaml:"kind" json:"kind"`
	Metadata       MetadataConfig       `yaml:"metadata" json:"metadata"`
	Network        NetworkConfig        `yaml:"network" json:"network"`
	Routing        RoutingConfig        `yaml:"routing" json:"routing"`
	Telemetry      TelemetryConfig      `yaml:"telemetry" json:"telemetry"`
	CircuitBreaker CircuitBreakerConfig `yaml:"circuit_breaker" json:"circuit_breaker"`
	Canary         CanaryConfig         `yaml:"canary" json:"canary"`
	FabricDomains  []FabricDomainConfig `yaml:"fabric_domains" json:"fabric_domains"`
	Nodes          []NodeConfig         `yaml:"nodes" json:"nodes"`
	Pools          []PoolConfig         `yaml:"pools" json:"pools"`
	Models         []ModelConfig        `yaml:"models" json:"models"`
}

// NodeFragment defines the reusable per-host wire fragment emitted by
// `<vendor>-box export-mesh --fragment` (schema_version: magic-box-node/v1).
type NodeFragment struct {
	SchemaVersion string               `yaml:"schema_version" json:"schema_version"`
	FabricDomains []FabricDomainConfig `yaml:"fabric_domains" json:"fabric_domains"`
	Nodes         []NodeConfig         `yaml:"nodes" json:"nodes"`
	Pools         []PoolConfig         `yaml:"pools" json:"pools"`
	Models        []ModelConfig        `yaml:"models" json:"models"`
}

// MetadataConfig holds cluster identity and provenance labels.
type MetadataConfig struct {
	Name        string            `yaml:"name" json:"name"`
	ClusterID   string            `yaml:"cluster_id" json:"cluster_id"`
	Environment string            `yaml:"environment" json:"environment"`
	Preset      string            `yaml:"preset,omitempty" json:"preset,omitempty"`
	Owner       string            `yaml:"owner,omitempty" json:"owner,omitempty"`
	Revision    string            `yaml:"revision,omitempty" json:"revision,omitempty"`
	Labels      map[string]string `yaml:"labels,omitempty" json:"labels,omitempty"`
}

// NetworkConfig defines data/admin bind surfaces, Tailnet rules, SSH settings, and bearer auth env vars.
type NetworkConfig struct {
	Mode                 NetworkMode      `yaml:"mode" json:"mode"`
	ListenDataPlane      string           `yaml:"listen_data_plane" json:"listen_data_plane"`
	ListenAdmin          string           `yaml:"listen_admin" json:"listen_admin"`
	RequirePrivateBind   *bool            `yaml:"require_private_bind,omitempty" json:"require_private_bind,omitempty"`
	AllowPublicBind      bool             `yaml:"allow_public_bind,omitempty" json:"allow_public_bind,omitempty"`
	AllowPrivateAdmin    bool             `yaml:"allow_private_admin,omitempty" json:"allow_private_admin,omitempty"`
	AllowPublicAdmin     bool             `yaml:"allow_public_admin,omitempty" json:"allow_public_admin,omitempty"`
	ExposeDebugHeaders   bool             `yaml:"expose_debug_headers,omitempty" json:"expose_debug_headers,omitempty"`
	AllowedCIDRs         []string         `yaml:"allowed_cidrs,omitempty" json:"allowed_cidrs,omitempty"`
	AllowedEgressDomains []string         `yaml:"allowed_egress_domains,omitempty" json:"allowed_egress_domains,omitempty"`
	Tailscale            *TailscaleConfig `yaml:"tailscale,omitempty" json:"tailscale,omitempty"`
	SSH                  *SSHConfig       `yaml:"ssh,omitempty" json:"ssh,omitempty"`
	Auth                 *AuthConfig      `yaml:"auth,omitempty" json:"auth,omitempty"`
}

// TailscaleConfig configures Tailnet CGNAT CIDR and ACL tag expectations.
type TailscaleConfig struct {
	TailnetCIDR     string `yaml:"tailnet_cidr" json:"tailnet_cidr"`
	MagicDNSSuffix  string `yaml:"magic_dns_suffix,omitempty" json:"magic_dns_suffix,omitempty"`
	RouterACLTag    string `yaml:"router_acl_tag" json:"router_acl_tag"`
	WorkerACLTag    string `yaml:"worker_acl_tag" json:"worker_acl_tag"`
	EnforceACLTags  bool   `yaml:"enforce_acl_tags" json:"enforce_acl_tags"`
	UseTailscaleSSH bool   `yaml:"use_tailscale_ssh" json:"use_tailscale_ssh"`
}

// SSHConfig configures bare-metal SSH emission parameters (env-var key paths only).
type SSHConfig struct {
	DefaultUser     string `yaml:"default_user" json:"default_user"`
	Port            int    `yaml:"port" json:"port"`
	IdentityFileEnv string `yaml:"identity_file_env" json:"identity_file_env"`
	StrictHostKey   string `yaml:"strict_host_key,omitempty" json:"strict_host_key,omitempty"`
}

// AuthConfig names environment variables holding runtime tokens (never raw secrets).
type AuthConfig struct {
	DataPlaneBearerEnv string `yaml:"data_plane_bearer_env,omitempty" json:"data_plane_bearer_env,omitempty"`
	AdminBearerEnv     string `yaml:"admin_bearer_env,omitempty" json:"admin_bearer_env,omitempty"`
	AdminAPIKeyEnv     string `yaml:"admin_api_key_env,omitempty" json:"admin_api_key_env,omitempty"`
}

// ScoreWeights parameterizes the composite scorer:
// w_cache*PrefixMatch - w_queue*NormQueue - w_cost*NormCost - w_latency*NormLatency.
type ScoreWeights struct {
	WCache   float64 `yaml:"w_cache" json:"w_cache"`
	WQueue   float64 `yaml:"w_queue" json:"w_queue"`
	WCost    float64 `yaml:"w_cost" json:"w_cost"`
	WLatency float64 `yaml:"w_latency,omitempty" json:"w_latency,omitempty"`
}

// CostBoundsConfig configures optional min/max hourly USD normalization bounds.
type CostBoundsConfig struct {
	MinUSDHr float64 `yaml:"min_usd_hr" json:"min_usd_hr"`
	MaxUSDHr float64 `yaml:"max_usd_hr" json:"max_usd_hr"`
}

// NormalizationConfig controls prefix chunking, queue scaling, KV soft/hard caps, and tie-breaking.
type NormalizationConfig struct {
	PrefixBlockBytes         int                  `yaml:"prefix_block_bytes" json:"prefix_block_bytes"`
	PrefixMaxBlocks          int                  `yaml:"prefix_max_blocks" json:"prefix_max_blocks"`
	PrefixMinBlocks          int                  `yaml:"prefix_min_blocks" json:"prefix_min_blocks"`
	PrefixCacheCapacity      int                  `yaml:"prefix_cache_capacity" json:"prefix_cache_capacity"`
	PrefixCacheTTLSec        int                  `yaml:"prefix_cache_ttl_sec" json:"prefix_cache_ttl_sec"`
	MaxQueueRef              int                  `yaml:"max_queue_ref" json:"max_queue_ref"`
	QueueSoftCap             int                  `yaml:"queue_soft_cap,omitempty" json:"queue_soft_cap,omitempty"`
	QueueHardCap             int                  `yaml:"queue_hard_cap,omitempty" json:"queue_hard_cap,omitempty"`
	PrefillTokensSoftCap     int                  `yaml:"prefill_tokens_soft_cap,omitempty" json:"prefill_tokens_soft_cap,omitempty"`
	MaxPrefillTokensInFlight int                  `yaml:"max_prefill_tokens_in_flight,omitempty" json:"max_prefill_tokens_in_flight,omitempty"`
	LatencyRefTTFTMs         float64              `yaml:"latency_ref_ttft_ms,omitempty" json:"latency_ref_ttft_ms,omitempty"`
	LatencyRefTBTMs          float64              `yaml:"latency_ref_tbt_ms,omitempty" json:"latency_ref_tbt_ms,omitempty"`
	KVSoftCap                float64              `yaml:"kv_soft_cap" json:"kv_soft_cap"`
	KVHardCap                float64              `yaml:"kv_hard_cap" json:"kv_hard_cap"`
	FailFastOnAllSaturated   bool                 `yaml:"fail_fast_on_all_saturated,omitempty" json:"fail_fast_on_all_saturated,omitempty"`
	EpsilonTieBand           *float64             `yaml:"epsilon_tie_band,omitempty" json:"epsilon_tie_band,omitempty"`
	CostTierScores           map[CostTier]float64 `yaml:"cost_tier_scores,omitempty" json:"cost_tier_scores,omitempty"`
	CostUSDHrBounds          *CostBoundsConfig    `yaml:"cost_usd_hr_bounds,omitempty" json:"cost_usd_hr_bounds,omitempty"`
}

// RoutingConfig defines scoring algorithm, weights, normalization, headers, body limits, and timeouts.
type RoutingConfig struct {
	Algorithm                       string                   `yaml:"algorithm" json:"algorithm"`
	Weights                         ScoreWeights             `yaml:"weights" json:"weights"`
	AllowStickyOverload             bool                     `yaml:"allow_sticky_overload,omitempty" json:"allow_sticky_overload,omitempty"`
	SLATierWeightOverrides          map[SLATier]ScoreWeights `yaml:"sla_tier_weight_overrides,omitempty" json:"sla_tier_weight_overrides,omitempty"`
	Normalization                   NormalizationConfig      `yaml:"normalization" json:"normalization"`
	StickySessionHeader             string                   `yaml:"sticky_session_header" json:"sticky_session_header"`
	VendorPinHeader                 string                   `yaml:"vendor_pin_header,omitempty" json:"vendor_pin_header,omitempty"`
	TrustInternalRoutingHeaders     bool                     `yaml:"trust_internal_routing_headers,omitempty" json:"trust_internal_routing_headers,omitempty"`
	AllowCrossVendorL7Fallback      *bool                    `yaml:"allow_cross_vendor_l7_fallback,omitempty" json:"allow_cross_vendor_l7_fallback,omitempty"`
	AllowModelFallback              bool                     `yaml:"allow_model_fallback,omitempty" json:"allow_model_fallback,omitempty"`
	RecoveryFailbackHoldSec         int                      `yaml:"recovery_failback_hold_sec,omitempty" json:"recovery_failback_hold_sec,omitempty"`
	PriorityLanes                   *PriorityLanesConfig     `yaml:"priority_lanes,omitempty" json:"priority_lanes,omitempty"`
	MaxRequestBodyBytes             int64                    `yaml:"max_request_body_bytes,omitempty" json:"max_request_body_bytes,omitempty"`
	MaxPreFirstByteRetries          *int                     `yaml:"max_pre_first_byte_retries,omitempty" json:"max_pre_first_byte_retries,omitempty"`
	UpstreamConnectTimeoutMs        int                      `yaml:"upstream_connect_timeout_ms" json:"upstream_connect_timeout_ms"`
	UpstreamResponseHeaderTimeoutMs int                      `yaml:"upstream_response_header_timeout_ms" json:"upstream_response_header_timeout_ms"`
	DownstreamWriteTimeoutMs        int                      `yaml:"downstream_write_timeout_ms,omitempty" json:"downstream_write_timeout_ms,omitempty"`
	ShutdownDrainTimeoutMs          int                      `yaml:"shutdown_drain_timeout_ms,omitempty" json:"shutdown_drain_timeout_ms,omitempty"`
}

// GenericMetricOverride customizes Prometheus metric names and KV scaling for an adapter.
type GenericMetricOverride struct {
	RunningMetric  string  `yaml:"running_metric,omitempty" json:"running_metric,omitempty"`
	WaitingMetric  string  `yaml:"waiting_metric,omitempty" json:"waiting_metric,omitempty"`
	QueueMetric    string  `yaml:"queue_metric,omitempty" json:"queue_metric,omitempty"`
	KVUsageMetric  string  `yaml:"kv_usage_metric,omitempty" json:"kv_usage_metric,omitempty"`
	CacheHitMetric string  `yaml:"cache_hit_metric,omitempty" json:"cache_hit_metric,omitempty"`
	KVUsageScale   float64 `yaml:"kv_usage_scale,omitempty" json:"kv_usage_scale,omitempty"`
}

// TelemetryConfig controls background Prometheus scraping cadence and caps.
type TelemetryConfig struct {
	Enabled            *bool                            `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	ScrapeIntervalMs   int                              `yaml:"scrape_interval_ms" json:"scrape_interval_ms"`
	ScrapeTimeoutMs    int                              `yaml:"scrape_timeout_ms" json:"scrape_timeout_ms"`
	StaleAfterMs       int                              `yaml:"stale_after_ms" json:"stale_after_ms"`
	ConcurrencyLimit   int                              `yaml:"concurrency_limit" json:"concurrency_limit"`
	MaxScrapeBodyBytes int64                            `yaml:"max_scrape_body_bytes,omitempty" json:"max_scrape_body_bytes,omitempty"`
	Adapters           map[string]GenericMetricOverride `yaml:"adapters,omitempty" json:"adapters,omitempty"`
}

// HalfOpenProbeConfig defines the synthetic decode probe used to validate silicon recovery.
type HalfOpenProbeConfig struct {
	Enabled          *bool  `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	EndpointPath     string `yaml:"endpoint_path" json:"endpoint_path"`
	Prompt           string `yaml:"prompt" json:"prompt"`
	MaxTokens        int    `yaml:"max_tokens" json:"max_tokens"`
	ProbeTimeoutMs   int    `yaml:"probe_timeout_ms" json:"probe_timeout_ms"`
	SuccessThreshold int    `yaml:"success_threshold" json:"success_threshold"`
}

// CircuitBreakerConfig configures the Zombie-GPU TTFT/TBT circuit breaker FSM.
type CircuitBreakerConfig struct {
	Enabled                 *bool               `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	TTFTTimeoutMs           int                 `yaml:"ttft_timeout_ms" json:"ttft_timeout_ms"`
	MaxTBTStallMs           int                 `yaml:"max_tbt_stall_ms" json:"max_tbt_stall_ms"`
	ConsecutiveStallsToTrip int                 `yaml:"consecutive_stalls_to_trip" json:"consecutive_stalls_to_trip"`
	Consecutive5xxToTrip    int                 `yaml:"consecutive_5xx_to_trip" json:"consecutive_5xx_to_trip"`
	WindowSec               int                 `yaml:"window_sec,omitempty" json:"window_sec,omitempty"`
	MinWindowSamples        int                 `yaml:"min_window_samples,omitempty" json:"min_window_samples,omitempty"`
	ZombieRateThreshold     float64             `yaml:"zombie_rate_threshold,omitempty" json:"zombie_rate_threshold,omitempty"`
	WindowZombieCountToTrip int                 `yaml:"window_zombie_count_to_trip,omitempty" json:"window_zombie_count_to_trip,omitempty"`
	SlowBurnTTFTRatio       float64             `yaml:"slow_burn_ttft_ratio,omitempty" json:"slow_burn_ttft_ratio,omitempty"`
	SlowBurnTTFTMs          float64             `yaml:"slow_burn_ttft_ms,omitempty" json:"slow_burn_ttft_ms,omitempty"`
	SlowBurnMinSamples      int                 `yaml:"slow_burn_min_samples,omitempty" json:"slow_burn_min_samples,omitempty"`
	SlowBurnTripOnDegraded  bool                `yaml:"slow_burn_trip_on_degraded,omitempty" json:"slow_burn_trip_on_degraded,omitempty"`
	OpenCooldownMs          int                 `yaml:"open_cooldown_ms" json:"open_cooldown_ms"`
	MaxCooldownMs           int                 `yaml:"max_cooldown_ms,omitempty" json:"max_cooldown_ms,omitempty"`
	HalfOpenMaxProbes       int                 `yaml:"half_open_max_probes,omitempty" json:"half_open_max_probes,omitempty"`
	HalfOpenProbe           HalfOpenProbeConfig `yaml:"half_open_probe" json:"half_open_probe"`
	EjectScope              string              `yaml:"eject_scope" json:"eject_scope"`
	NoHealthyBackendsMode   string              `yaml:"no_healthy_backends_mode" json:"no_healthy_backends_mode"`
}

// AutoRollbackConfig defines sticky canary rollback thresholds against baseline pools.
type AutoRollbackConfig struct {
	Enabled                *bool   `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	MinRequestsWindow      int     `yaml:"min_requests_window" json:"min_requests_window"`
	WindowSec              int     `yaml:"window_sec" json:"window_sec"`
	MaxErrorRatePct        float64 `yaml:"max_error_rate_pct" json:"max_error_rate_pct"`
	MaxTTFTRatioVsBaseline float64 `yaml:"max_ttft_ratio_vs_baseline" json:"max_ttft_ratio_vs_baseline"`
	MaxTBTRatioVsBaseline  float64 `yaml:"max_tbt_ratio_vs_baseline" json:"max_tbt_ratio_vs_baseline"`
	MaxZombieTripsInWindow int     `yaml:"max_zombie_trips_in_window" json:"max_zombie_trips_in_window"`
	StickyRollback         *bool   `yaml:"sticky_rollback,omitempty" json:"sticky_rollback,omitempty"`
	RollbackAction         string  `yaml:"rollback_action" json:"rollback_action"`
}

// CanaryExperimentConfig pairs one vanilla baseline pool (USE_PATCH=0) with one surgical pool (USE_PATCH=1).
type CanaryExperimentConfig struct {
	ExperimentID      string             `yaml:"experiment_id" json:"experiment_id"`
	Enabled           *bool              `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	ModelID           string             `yaml:"model_id" json:"model_id"`
	BaselinePoolID    string             `yaml:"baseline_pool_id" json:"baseline_pool_id"`
	CanaryPoolID      string             `yaml:"canary_pool_id" json:"canary_pool_id"`
	Mode              CanaryMode         `yaml:"mode" json:"mode"`
	TrafficSplitPct   float64            `yaml:"traffic_split_pct" json:"traffic_split_pct"`
	ShadowSamplePct   float64            `yaml:"shadow_sample_pct" json:"shadow_sample_pct"`
	ShadowTimeoutMs   int                `yaml:"shadow_timeout_ms" json:"shadow_timeout_ms"`
	SessionStickiness bool               `yaml:"session_stickiness" json:"session_stickiness"`
	RequireMatchedSKU bool               `yaml:"require_matched_sku" json:"require_matched_sku"`
	AutoRollback      AutoRollbackConfig `yaml:"auto_rollback" json:"auto_rollback"`
}

// CanaryConfig configures surgical kernel canary rollout experiments.
type CanaryConfig struct {
	Enabled             bool                     `yaml:"enabled" json:"enabled"`
	HeaderOverride      string                   `yaml:"header_override" json:"header_override"`
	MaxConcurrentShadow int                      `yaml:"max_concurrent_shadow,omitempty" json:"max_concurrent_shadow,omitempty"`
	Experiments         []CanaryExperimentConfig `yaml:"experiments" json:"experiments"`
}

// FabricDomainConfig defines an isolated single-vendor physical interconnect / collective boundary.
type FabricDomainConfig struct {
	DomainID         string   `yaml:"domain_id" json:"domain_id"`
	Vendor           Vendor   `yaml:"vendor" json:"vendor"`
	InterconnectKind string   `yaml:"interconnect_kind" json:"interconnect_kind"`
	CollectiveStack  string   `yaml:"collective_stack" json:"collective_stack"`
	Scope            string   `yaml:"scope" json:"scope"`
	MTU              int      `yaml:"mtu,omitempty" json:"mtu,omitempty"`
	NodeIDs          []string `yaml:"node_ids" json:"node_ids"`
}

// HypervisorConfig links a bare-metal node to its sibling hypervisor stack definition.
type HypervisorConfig struct {
	Kind             HypervisorKind `yaml:"kind" json:"kind"`
	StackConfigRef   string         `yaml:"stack_config_ref,omitempty" json:"stack_config_ref,omitempty"`
	PartitionSummary string         `yaml:"partition_summary,omitempty" json:"partition_summary,omitempty"`
}

// NodeCostConfig records ordinal pricing tier and optional operator-supplied hourly rate.
type NodeCostConfig struct {
	CostTier      CostTier `yaml:"cost_tier" json:"cost_tier"`
	HourlyUSD     *float64 `yaml:"hourly_usd,omitempty" json:"hourly_usd,omitempty"`
	PricingSource string   `yaml:"pricing_source,omitempty" json:"pricing_source,omitempty"`
}

// NodeConfig describes a physical bare-metal accelerator host.
type NodeConfig struct {
	NodeID            string           `yaml:"node_id" json:"node_id"`
	DisplayName       string           `yaml:"display_name" json:"display_name"`
	Provider          string           `yaml:"provider" json:"provider"`
	Region            string           `yaml:"region" json:"region"`
	Vendor            Vendor           `yaml:"vendor" json:"vendor"`
	SKU               string           `yaml:"sku" json:"sku"`
	Arch              string           `yaml:"arch" json:"arch"`
	DeviceCount       int              `yaml:"device_count" json:"device_count"`
	HBMGiBPerDevice   float64          `yaml:"hbm_gib_per_device" json:"hbm_gib_per_device"`
	HostRAMGiB        float64          `yaml:"host_ram_gib,omitempty" json:"host_ram_gib,omitempty"`
	HostRAMReserveGiB float64          `yaml:"host_ram_reserve_gib,omitempty" json:"host_ram_reserve_gib,omitempty"`
	FabricDomainID    string           `yaml:"fabric_domain_id" json:"fabric_domain_id"`
	TailscaleIP       string           `yaml:"tailscale_ip,omitempty" json:"tailscale_ip,omitempty"`
	SSHHost           string           `yaml:"ssh_host,omitempty" json:"ssh_host,omitempty"`
	Hypervisor        HypervisorConfig `yaml:"hypervisor" json:"hypervisor"`
	Cost              NodeCostConfig   `yaml:"cost" json:"cost"`
}

// ParallelismConfig declares intra-slice TP/PP/EP/DP dimensions.
type ParallelismConfig struct {
	TP int `yaml:"tp" json:"tp"`
	PP int `yaml:"pp" json:"pp"`
	EP int `yaml:"ep" json:"ep"`
	DP int `yaml:"dp" json:"dp"`
}

// HardwareSliceConfig declares vendor-specific physical partitioning (MIG/MPS, XCD/NPS, LNC, TPU).
type HardwareSliceConfig struct {
	Kind                 string  `yaml:"kind" json:"kind"`
	GPUIndices           []int   `yaml:"gpu_indices,omitempty" json:"gpu_indices,omitempty"`
	NUMANode             *int    `yaml:"numa_node,omitempty" json:"numa_node,omitempty"`
	MIGProfile           string  `yaml:"mig_profile,omitempty" json:"mig_profile,omitempty"`
	MIGSliceID           string  `yaml:"mig_slice_id,omitempty" json:"mig_slice_id,omitempty"`
	MPSActiveThreadPct   float64 `yaml:"mps_active_thread_pct,omitempty" json:"mps_active_thread_pct,omitempty"`
	MPSPinnedMemLimitGiB float64 `yaml:"mps_pinned_mem_limit_gib,omitempty" json:"mps_pinned_mem_limit_gib,omitempty"`
	ComputeMode          string  `yaml:"compute_mode,omitempty" json:"compute_mode,omitempty"`
	MemoryMode           string  `yaml:"memory_mode,omitempty" json:"memory_mode,omitempty"`
	XCDSliceIndices      []int   `yaml:"xcd_slice_indices,omitempty" json:"xcd_slice_indices,omitempty"`
	Chips                int     `yaml:"chips,omitempty" json:"chips,omitempty"`
	LNCConfig            int     `yaml:"lnc_config,omitempty" json:"lnc_config,omitempty"`
	VisibleLNCCores      string  `yaml:"visible_lnc_cores,omitempty" json:"visible_lnc_cores,omitempty"`
	InterstageTransport  string  `yaml:"interstage_transport,omitempty" json:"interstage_transport,omitempty"`
	TPUChips             int     `yaml:"tpu_chips,omitempty" json:"tpu_chips,omitempty"`
	TopologySlice        string  `yaml:"topology_slice,omitempty" json:"topology_slice,omitempty"`
}

// SliceConfig describes one addressable HTTP inference endpoint backed by a hardware slice.
type SliceConfig struct {
	SliceID                  string              `yaml:"slice_id" json:"slice_id"`
	NodeID                   string              `yaml:"node_id" json:"node_id"`
	HypervisorRefID          string              `yaml:"hypervisor_ref_id,omitempty" json:"hypervisor_ref_id,omitempty"`
	Endpoint                 string              `yaml:"endpoint" json:"endpoint"`
	HealthPath               string              `yaml:"health_path,omitempty" json:"health_path,omitempty"`
	MetricsPath              string              `yaml:"metrics_path,omitempty" json:"metrics_path,omitempty"`
	TelemetryAdapter         TelemetryAdapter    `yaml:"telemetry_adapter" json:"telemetry_adapter"`
	APIKeyEnv                string              `yaml:"api_key_env,omitempty" json:"api_key_env,omitempty"`
	ServingRole              string              `yaml:"serving_role,omitempty" json:"serving_role,omitempty"`
	KVTransferDomain         string              `yaml:"kv_transfer_domain,omitempty" json:"kv_transfer_domain,omitempty"`
	HBMBudgetGiB             float64             `yaml:"hbm_budget_gib" json:"hbm_budget_gib"`
	MaxContextTokens         int                 `yaml:"max_context_tokens" json:"max_context_tokens"`
	MaxQueueRef              int                 `yaml:"max_queue_ref,omitempty" json:"max_queue_ref,omitempty"`
	QueueSoftCap             int                 `yaml:"queue_soft_cap,omitempty" json:"queue_soft_cap,omitempty"`
	QueueHardCap             int                 `yaml:"queue_hard_cap,omitempty" json:"queue_hard_cap,omitempty"`
	PrefillTokensSoftCap     int                 `yaml:"prefill_tokens_soft_cap,omitempty" json:"prefill_tokens_soft_cap,omitempty"`
	MaxPrefillTokensInFlight int                 `yaml:"max_prefill_tokens_in_flight,omitempty" json:"max_prefill_tokens_in_flight,omitempty"`
	ResidencyPolicy          ResidencyPolicy     `yaml:"residency_policy,omitempty" json:"residency_policy,omitempty"`
	HostRAMOffloadGiB        float64             `yaml:"host_ram_offload_gib,omitempty" json:"host_ram_offload_gib,omitempty"`
	SleepMode                *SleepModeConfig    `yaml:"sleep_mode,omitempty" json:"sleep_mode,omitempty"`
	TTFTTimeoutMs            int                 `yaml:"ttft_timeout_ms,omitempty" json:"ttft_timeout_ms,omitempty"`
	MaxTBTStallMs            int                 `yaml:"max_tbt_stall_ms,omitempty" json:"max_tbt_stall_ms,omitempty"`
	Weight                   int                 `yaml:"weight,omitempty" json:"weight,omitempty"`
	UsePatch                 bool                `yaml:"use_patch" json:"use_patch"`
	Parallelism              ParallelismConfig   `yaml:"parallelism" json:"parallelism"`
	HardwareSlice            HardwareSliceConfig `yaml:"hardware_slice" json:"hardware_slice"`
}

// PoolConfig groups slices of a single vendor/fabric/dtype serving one logical model.
type PoolConfig struct {
	PoolID             string        `yaml:"pool_id" json:"pool_id"`
	DisplayName        string        `yaml:"display_name,omitempty" json:"display_name,omitempty"`
	ModelID            string        `yaml:"model_id" json:"model_id"`
	UpstreamModelID    string        `yaml:"upstream_model_id,omitempty" json:"upstream_model_id,omitempty"`
	HFRepo             string        `yaml:"hf_repo,omitempty" json:"hf_repo,omitempty"`
	Role               string        `yaml:"role" json:"role"`
	SLATier            SLATier       `yaml:"sla_tier" json:"sla_tier"`
	Vendor             Vendor        `yaml:"vendor" json:"vendor"`
	FabricDomainID     string        `yaml:"fabric_domain_id" json:"fabric_domain_id"`
	WeightDType        QuantFormat   `yaml:"weight_dtype" json:"weight_dtype"`
	RequireNativeQuant bool          `yaml:"require_native_quant" json:"require_native_quant"`
	Engine             string        `yaml:"engine" json:"engine"`
	RecoveryRole       RecoveryRole  `yaml:"recovery_role,omitempty" json:"recovery_role,omitempty"`
	PatchMode          PatchMode     `yaml:"patch_mode" json:"patch_mode"`
	PatchEnvVar        string        `yaml:"patch_env_var,omitempty" json:"patch_env_var,omitempty"`
	CostTier           CostTier      `yaml:"cost_tier" json:"cost_tier"`
	Priority           int           `yaml:"priority" json:"priority"`
	TTFTTimeoutMs      int           `yaml:"ttft_timeout_ms,omitempty" json:"ttft_timeout_ms,omitempty"`
	MaxTBTStallMs      int           `yaml:"max_tbt_stall_ms,omitempty" json:"max_tbt_stall_ms,omitempty"`
	Slices             []SliceConfig `yaml:"slices" json:"slices"`
}

// ModelConfig exposes a logical model ID across one or more backing pools.
type ModelConfig struct {
	ModelID        string   `yaml:"model_id" json:"model_id"`
	DisplayName    string   `yaml:"display_name,omitempty" json:"display_name,omitempty"`
	Aliases        []string `yaml:"aliases,omitempty" json:"aliases,omitempty"`
	Capabilities   []string `yaml:"capabilities,omitempty" json:"capabilities,omitempty"`
	DefaultSLATier SLATier  `yaml:"default_sla_tier" json:"default_sla_tier"`
	PoolIDs        []string `yaml:"pool_ids" json:"pool_ids"`
	FallbackModels []string `yaml:"fallback_models,omitempty" json:"fallback_models,omitempty"`
	APIProtocols   []string `yaml:"api_protocols,omitempty" json:"api_protocols,omitempty"`
}

// GuardViolation records a single diagnostic emitted by Validate.
type GuardViolation struct {
	Code        string   `json:"code"`
	Severity    Severity `json:"severity"`
	Scope       string   `json:"scope"`
	Message     string   `json:"message"`
	Remediation string   `json:"remediation"`
}

// MIGProfileSpec describes verified ECC-on NVIDIA MIG compute/memory slot and HBM bounds.
type MIGProfileSpec struct {
	Name          string
	ComputeSlices int
	MemorySlices  int
	UsableHBMGiB  float64
}

// HardwareProfile defines verified architectural bounds for an accelerator SKU.
type HardwareProfile struct {
	SKU                    string
	Vendor                 Vendor
	Hypervisor             HypervisorKind
	Arch                   string
	HBMGiBPerAccelerator   float64
	NativeFP8              bool
	NativeFP8Format        QuantFormat
	NativeNVFP4            bool
	NativeMXFP4            bool
	NativeMXFP8            bool
	NoBF16                 bool
	SupportedSliceKinds    []string
	SupportedMemModes      []string
	SupportedInterconnects []string
	PatchKillSwitchEnv     string
	MIGProfiles            map[string]MIGProfileSpec
	NVLinkBridgePairs      [][2]int
	PhysicalCoresPerChip   int
	DefaultLNC             int
	SupportedLNCs          []int
}

// NodePlanSummary summarizes planned HBM utilization and slice count for one physical node.
type NodePlanSummary struct {
	NodeID          string   `json:"node_id"`
	Vendor          Vendor   `json:"vendor"`
	SKU             string   `json:"sku"`
	Arch            string   `json:"arch"`
	FabricDomainID  string   `json:"fabric_domain_id"`
	TotalHBMGiB     float64  `json:"total_hbm_gib"`
	AllocatedHBMGiB float64  `json:"allocated_hbm_gib"`
	UtilizationPct  float64  `json:"utilization_pct"`
	SliceCount      int      `json:"slice_count"`
	CostTier        CostTier `json:"cost_tier"`
	HourlyUSD       *float64 `json:"hourly_usd,omitempty"`
}

// ModelRouteSummary summarizes deterministic pool ordering and vendor federation for one model.
type ModelRouteSummary struct {
	ModelID        string   `json:"model_id"`
	DefaultSLATier SLATier  `json:"default_sla_tier"`
	OrderedPoolIDs []string `json:"ordered_pool_ids"`
	SliceCount     int      `json:"slice_count"`
	Vendors        []Vendor `json:"vendors"`
	HasCanary      bool     `json:"has_canary"`
}

// PlanReport is the deterministic offline planning output for a MeshConfig.
type PlanReport struct {
	MeshName           string              `json:"mesh_name"`
	ClusterID          string              `json:"cluster_id"`
	Feasible           bool                `json:"feasible"`
	HasWarnings        bool                `json:"has_warnings"`
	HasDegradedCompute bool                `json:"has_degraded_compute"`
	NodeCount          int                 `json:"node_count"`
	FabricDomainCount  int                 `json:"fabric_domain_count"`
	PoolCount          int                 `json:"pool_count"`
	SliceCount         int                 `json:"slice_count"`
	ModelCount         int                 `json:"model_count"`
	TotalHBMGiB        float64             `json:"total_hbm_gib"`
	AllocatedHBMGiB    float64             `json:"allocated_hbm_gib"`
	Nodes              []NodePlanSummary   `json:"nodes"`
	ModelRoutes        []ModelRouteSummary `json:"model_routes"`
	Invariants         map[string]string   `json:"invariants"`
	Violations         []GuardViolation    `json:"violations"`
}

// BoolPtr returns a pointer to the supplied boolean value.
func BoolPtr(v bool) *bool {
	return &v
}

// IntPtr returns a pointer to the supplied int value.
func IntPtr(v int) *int {
	return &v
}

// Float64Ptr returns a pointer to the supplied float64 value.
func Float64Ptr(v float64) *float64 {
	return &v
}

// EffectiveEpsilonTieBand returns the configured tie-band epsilon (preserving explicit 0.0)
// or the canonical default 0.02 when unset.
func (n NormalizationConfig) EffectiveEpsilonTieBand() float64 {
	if n.EpsilonTieBand == nil {
		return 0.02
	}
	return *n.EpsilonTieBand
}

// EffectiveMaxPreFirstByteRetries returns the configured retry count (preserving explicit 0)
// or the canonical default 2 when unset.
func (r RoutingConfig) EffectiveMaxPreFirstByteRetries() int {
	if r.MaxPreFirstByteRetries == nil {
		return 2
	}
	return *r.MaxPreFirstByteRetries
}

// IsPrivateBindRequired reports whether private/loopback binding is enforced for cfg.
func IsPrivateBindRequired(cfg *MeshConfig) bool {
	if cfg == nil || cfg.Network.RequirePrivateBind == nil {
		return true
	}
	return *cfg.Network.RequirePrivateBind
}
