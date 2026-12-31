// SPDX-License-Identifier: Apache-2.0

package planner

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"

	"go.yaml.in/yaml/v3"
)

const (
	maxYAMLDepth = 32
	maxYAMLNodes = 50000
	maxYAMLAlias = 100
)

// LoadConfig reads a mesh.yaml file from disk with a strict 2 MiB size cap and decodes it via ParseConfig.
func LoadConfig(path string) (*MeshConfig, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open mesh config %q: %w", path, err)
	}
	defer func() {
		_ = f.Close()
	}()

	if fi, statErr := f.Stat(); statErr == nil && fi.Size() > MaxConfigFileBytes {
		return nil, fmt.Errorf("mesh config %q exceeds maximum size of %d bytes", path, MaxConfigFileBytes)
	}

	data, err := io.ReadAll(io.LimitReader(f, MaxConfigFileBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read mesh config %q: %w", path, err)
	}
	if int64(len(data)) > MaxConfigFileBytes {
		return nil, fmt.Errorf("mesh config %q exceeds maximum size of %d bytes", path, MaxConfigFileBytes)
	}

	return ParseConfig(data)
}

// ParseConfig strictly decodes a single-document YAML MeshConfig using KnownFields(true),
// guards against YAML alias/depth bombs, and applies canonical defaults.
func ParseConfig(data []byte) (*MeshConfig, error) {
	if int64(len(data)) > MaxConfigFileBytes {
		return nil, fmt.Errorf("mesh config payload exceeds maximum size of %d bytes", MaxConfigFileBytes)
	}

	// Pass 1: AST safety pass (empty check, single-document check, depth & alias bounds).
	var rootNode yaml.Node
	nodeDec := yaml.NewDecoder(bytes.NewReader(data))
	if err := nodeDec.Decode(&rootNode); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("empty YAML mesh configuration")
		}
		return nil, fmt.Errorf("parse YAML syntax: %w", err)
	}

	var extraNode yaml.Node
	if err := nodeDec.Decode(&extraNode); !errors.Is(err, io.EOF) {
		if err == nil {
			return nil, fmt.Errorf("multiple YAML documents are not allowed in mesh configuration")
		}
		return nil, fmt.Errorf("invalid trailing YAML document: %w", err)
	}

	nodeCount := 0
	aliasCount := 0
	if err := inspectYAMLNode(&rootNode, 0, &nodeCount, &aliasCount); err != nil {
		return nil, err
	}

	// Pass 2: Strict typed decode rejecting any unknown field.
	var cfg MeshConfig
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&cfg); err != nil {
		return nil, fmt.Errorf("decode mesh configuration: %w", err)
	}

	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("multiple YAML documents are not allowed in mesh configuration")
	}

	ApplyDefaults(&cfg)
	return &cfg, nil
}

func inspectYAMLNode(n *yaml.Node, depth int, nodeCount, aliasCount *int) error {
	if n == nil {
		return nil
	}
	if depth > maxYAMLDepth {
		return fmt.Errorf("YAML nesting depth exceeds limit (%d)", maxYAMLDepth)
	}
	*nodeCount++
	if *nodeCount > maxYAMLNodes {
		return fmt.Errorf("YAML node count exceeds limit (%d)", maxYAMLNodes)
	}
	if n.Kind == yaml.AliasNode {
		*aliasCount++
		if *aliasCount > maxYAMLAlias {
			return fmt.Errorf("YAML alias count exceeds limit (%d)", maxYAMLAlias)
		}
		return nil
	}
	for _, child := range n.Content {
		if err := inspectYAMLNode(child, depth+1, nodeCount, aliasCount); err != nil {
			return err
		}
	}
	return nil
}

// ApplyDefaults populates canonical v1 defaults onto cfg without overwriting explicit non-zero values.
func ApplyDefaults(cfg *MeshConfig) {
	if cfg == nil {
		return
	}

	// Network defaults
	if cfg.Network.ListenDataPlane == "" {
		cfg.Network.ListenDataPlane = "127.0.0.1:8080"
	}
	if cfg.Network.ListenAdmin == "" {
		cfg.Network.ListenAdmin = "127.0.0.1:9090"
	}
	if cfg.Network.RequirePrivateBind == nil {
		cfg.Network.RequirePrivateBind = BoolPtr(true)
	}
	if len(cfg.Network.AllowedCIDRs) == 0 {
		cfg.Network.AllowedCIDRs = []string{
			"100.64.0.0/10",
			"127.0.0.0/8",
			"10.0.0.0/8",
			"172.16.0.0/12",
			"192.168.0.0/16",
		}
	}
	if cfg.Network.Tailscale != nil {
		if cfg.Network.Tailscale.TailnetCIDR == "" {
			cfg.Network.Tailscale.TailnetCIDR = "100.64.0.0/10"
		}
		if cfg.Network.Tailscale.RouterACLTag == "" {
			cfg.Network.Tailscale.RouterACLTag = "tag:magic-box-mesh"
		}
		if cfg.Network.Tailscale.WorkerACLTag == "" {
			cfg.Network.Tailscale.WorkerACLTag = "tag:magic-box-worker"
		}
	}
	if cfg.Network.SSH != nil {
		if cfg.Network.SSH.DefaultUser == "" {
			cfg.Network.SSH.DefaultUser = "ubuntu"
		}
		if cfg.Network.SSH.Port == 0 {
			cfg.Network.SSH.Port = 22
		}
		if cfg.Network.SSH.IdentityFileEnv == "" {
			cfg.Network.SSH.IdentityFileEnv = "MAGIC_BOX_SSH_KEY"
		}
		if cfg.Network.SSH.StrictHostKey == "" {
			cfg.Network.SSH.StrictHostKey = "accept-new"
		}
	}

	// Routing defaults
	if cfg.Routing.Algorithm == "" {
		cfg.Routing.Algorithm = "composite_kv_queue_cost"
	}
	if cfg.Routing.Weights.WCache == 0 && cfg.Routing.Weights.WQueue == 0 && cfg.Routing.Weights.WCost == 0 {
		cfg.Routing.Weights = ScoreWeights{
			WCache: 0.35,
			WQueue: 0.55,
			WCost:  0.10,
		}
	}
	if cfg.Routing.Normalization.PrefixBlockBytes == 0 {
		cfg.Routing.Normalization.PrefixBlockBytes = 128
	}
	if cfg.Routing.Normalization.PrefixMaxBlocks == 0 {
		cfg.Routing.Normalization.PrefixMaxBlocks = 256
	}
	if cfg.Routing.Normalization.PrefixMinBlocks == 0 {
		cfg.Routing.Normalization.PrefixMinBlocks = 1
	}
	if cfg.Routing.Normalization.PrefixCacheCapacity == 0 {
		cfg.Routing.Normalization.PrefixCacheCapacity = 65536
	}
	if cfg.Routing.Normalization.PrefixCacheTTLSec == 0 {
		cfg.Routing.Normalization.PrefixCacheTTLSec = 300
	}
	if cfg.Routing.Normalization.MaxQueueRef == 0 {
		cfg.Routing.Normalization.MaxQueueRef = 16
	}
	if cfg.Routing.Normalization.KVSoftCap == 0 {
		cfg.Routing.Normalization.KVSoftCap = 0.80
	}
	if cfg.Routing.Normalization.KVHardCap == 0 {
		cfg.Routing.Normalization.KVHardCap = 0.95
	}
	if cfg.Routing.Normalization.EpsilonTieBand == nil {
		cfg.Routing.Normalization.EpsilonTieBand = Float64Ptr(0.02)
	}
	if cfg.Routing.Normalization.CostTierScores == nil {
		cfg.Routing.Normalization.CostTierScores = map[CostTier]float64{}
	}
	defaultCostScores := map[CostTier]float64{
		CostSpotBurst: 0.15,
		CostEconomy:   0.35,
		CostWorkhorse: 0.65,
		CostFlagship:  1.00,
	}
	for tier, score := range defaultCostScores {
		if _, exists := cfg.Routing.Normalization.CostTierScores[tier]; !exists {
			cfg.Routing.Normalization.CostTierScores[tier] = score
		}
	}
	if cfg.Routing.StickySessionHeader == "" {
		cfg.Routing.StickySessionHeader = "X-MagicBox-Session-ID"
	}
	if cfg.Routing.VendorPinHeader == "" {
		cfg.Routing.VendorPinHeader = "X-MagicBox-Vendor"
	}
	if cfg.Routing.AllowCrossVendorL7Fallback == nil {
		cfg.Routing.AllowCrossVendorL7Fallback = BoolPtr(true)
	}
	if cfg.Routing.MaxRequestBodyBytes == 0 {
		cfg.Routing.MaxRequestBodyBytes = DefaultMaxBodyBytes
	}
	if cfg.Routing.MaxPreFirstByteRetries == nil {
		cfg.Routing.MaxPreFirstByteRetries = IntPtr(2)
	}
	if cfg.Routing.UpstreamConnectTimeoutMs == 0 {
		cfg.Routing.UpstreamConnectTimeoutMs = 2000
	}
	if cfg.Routing.UpstreamResponseHeaderTimeoutMs == 0 {
		cfg.Routing.UpstreamResponseHeaderTimeoutMs = 15000
	}
	if cfg.Routing.DownstreamWriteTimeoutMs == 0 {
		cfg.Routing.DownstreamWriteTimeoutMs = 15000
	}
	if cfg.Routing.ShutdownDrainTimeoutMs == 0 {
		cfg.Routing.ShutdownDrainTimeoutMs = 30000
	}

	// Telemetry defaults
	if cfg.Telemetry.Enabled == nil {
		cfg.Telemetry.Enabled = BoolPtr(true)
	}
	if cfg.Telemetry.ScrapeIntervalMs == 0 {
		cfg.Telemetry.ScrapeIntervalMs = 500
	}
	if cfg.Telemetry.ScrapeTimeoutMs == 0 {
		cfg.Telemetry.ScrapeTimeoutMs = 300
	}
	if cfg.Telemetry.StaleAfterMs == 0 {
		cfg.Telemetry.StaleAfterMs = cfg.Telemetry.ScrapeIntervalMs * 3
	}
	if cfg.Telemetry.ConcurrencyLimit == 0 {
		cfg.Telemetry.ConcurrencyLimit = 32
	}
	if cfg.Telemetry.MaxScrapeBodyBytes == 0 {
		cfg.Telemetry.MaxScrapeBodyBytes = DefaultMaxScrapeBody
	}

	// Circuit breaker defaults
	if cfg.CircuitBreaker.Enabled == nil {
		cfg.CircuitBreaker.Enabled = BoolPtr(true)
	}
	if cfg.CircuitBreaker.TTFTTimeoutMs == 0 {
		cfg.CircuitBreaker.TTFTTimeoutMs = 30000
	}
	if cfg.CircuitBreaker.MaxTBTStallMs == 0 {
		cfg.CircuitBreaker.MaxTBTStallMs = 5000
	}
	if cfg.CircuitBreaker.ConsecutiveStallsToTrip == 0 {
		cfg.CircuitBreaker.ConsecutiveStallsToTrip = 3
	}
	if cfg.CircuitBreaker.Consecutive5xxToTrip == 0 {
		cfg.CircuitBreaker.Consecutive5xxToTrip = 3
	}
	if cfg.CircuitBreaker.WindowSec == 0 {
		cfg.CircuitBreaker.WindowSec = 30
	}
	if cfg.CircuitBreaker.MinWindowSamples == 0 {
		cfg.CircuitBreaker.MinWindowSamples = 5
	}
	if cfg.CircuitBreaker.ZombieRateThreshold == 0 {
		cfg.CircuitBreaker.ZombieRateThreshold = 0.50
	}
	if cfg.CircuitBreaker.OpenCooldownMs == 0 {
		cfg.CircuitBreaker.OpenCooldownMs = 15000
	}
	if cfg.CircuitBreaker.MaxCooldownMs == 0 {
		if cfg.CircuitBreaker.OpenCooldownMs > 120000 {
			cfg.CircuitBreaker.MaxCooldownMs = cfg.CircuitBreaker.OpenCooldownMs
		} else {
			cfg.CircuitBreaker.MaxCooldownMs = 120000
		}
	}
	if cfg.CircuitBreaker.HalfOpenMaxProbes == 0 {
		cfg.CircuitBreaker.HalfOpenMaxProbes = 1
	}
	if cfg.CircuitBreaker.HalfOpenProbe.Enabled == nil {
		cfg.CircuitBreaker.HalfOpenProbe.Enabled = BoolPtr(true)
	}
	if cfg.CircuitBreaker.HalfOpenProbe.EndpointPath == "" {
		cfg.CircuitBreaker.HalfOpenProbe.EndpointPath = "/v1/chat/completions"
	}
	if cfg.CircuitBreaker.HalfOpenProbe.Prompt == "" {
		cfg.CircuitBreaker.HalfOpenProbe.Prompt = "ping"
	}
	if cfg.CircuitBreaker.HalfOpenProbe.MaxTokens == 0 {
		cfg.CircuitBreaker.HalfOpenProbe.MaxTokens = 4
	}
	if cfg.CircuitBreaker.HalfOpenProbe.ProbeTimeoutMs == 0 {
		cfg.CircuitBreaker.HalfOpenProbe.ProbeTimeoutMs = 5000
	}
	if cfg.CircuitBreaker.HalfOpenProbe.SuccessThreshold == 0 {
		cfg.CircuitBreaker.HalfOpenProbe.SuccessThreshold = 2
	}
	if cfg.CircuitBreaker.EjectScope == "" {
		cfg.CircuitBreaker.EjectScope = "slice"
	}
	if cfg.CircuitBreaker.NoHealthyBackendsMode == "" {
		cfg.CircuitBreaker.NoHealthyBackendsMode = "fail_closed"
	}

	// Canary defaults
	if cfg.Canary.HeaderOverride == "" {
		cfg.Canary.HeaderOverride = "X-MagicBox-Canary"
	}
	if cfg.Canary.MaxConcurrentShadow == 0 {
		cfg.Canary.MaxConcurrentShadow = 16
	}
	for i := range cfg.Canary.Experiments {
		exp := &cfg.Canary.Experiments[i]
		if exp.Enabled == nil {
			exp.Enabled = BoolPtr(true)
		}
		if exp.ShadowTimeoutMs == 0 {
			exp.ShadowTimeoutMs = 10000
		}
		if exp.AutoRollback.Enabled == nil {
			exp.AutoRollback.Enabled = BoolPtr(true)
		}
		if exp.AutoRollback.StickyRollback == nil {
			exp.AutoRollback.StickyRollback = BoolPtr(true)
		}
		if exp.AutoRollback.MinRequestsWindow == 0 {
			exp.AutoRollback.MinRequestsWindow = 20
		}
		if exp.AutoRollback.WindowSec == 0 {
			exp.AutoRollback.WindowSec = 60
		}
		if exp.AutoRollback.MaxErrorRatePct == 0 {
			exp.AutoRollback.MaxErrorRatePct = 1.0
		}
		if exp.AutoRollback.MaxTTFTRatioVsBaseline == 0 {
			exp.AutoRollback.MaxTTFTRatioVsBaseline = 1.50
		}
		if exp.AutoRollback.MaxTBTRatioVsBaseline == 0 {
			exp.AutoRollback.MaxTBTRatioVsBaseline = 1.35
		}
		if exp.AutoRollback.MaxZombieTripsInWindow == 0 {
			exp.AutoRollback.MaxZombieTripsInWindow = 1
		}
		if exp.AutoRollback.RollbackAction == "" {
			exp.AutoRollback.RollbackAction = "set_split_zero_and_quarantine"
		}
	}

	// Fabric domain defaults
	for i := range cfg.FabricDomains {
		if cfg.FabricDomains[i].Scope == "" {
			cfg.FabricDomains[i].Scope = "intra_node"
		}
	}

	// Node defaults
	for i := range cfg.Nodes {
		if cfg.Nodes[i].Cost.PricingSource == "" {
			if cfg.Nodes[i].Cost.HourlyUSD != nil {
				cfg.Nodes[i].Cost.PricingSource = "operator_configured"
			} else {
				cfg.Nodes[i].Cost.PricingSource = "unpriced"
			}
		}
	}

	// Pool and slice defaults
	for i := range cfg.Pools {
		pool := &cfg.Pools[i]
		if pool.UpstreamModelID == "" {
			pool.UpstreamModelID = pool.ModelID
		}
		if pool.Priority == 0 {
			pool.Priority = 100
		}
		for j := range pool.Slices {
			sl := &pool.Slices[j]
			if sl.HealthPath == "" {
				sl.HealthPath = "/health"
			}
			if sl.MetricsPath == "" {
				sl.MetricsPath = "/metrics"
			}
			if sl.MaxQueueRef == 0 {
				sl.MaxQueueRef = cfg.Routing.Normalization.MaxQueueRef
			}
			if sl.Weight == 0 {
				sl.Weight = 1
			}
			if sl.Parallelism.TP == 0 && sl.Parallelism.PP == 0 && sl.Parallelism.EP == 0 && sl.Parallelism.DP == 0 {
				sl.Parallelism = ParallelismConfig{TP: 1, PP: 1, EP: 1, DP: 1}
			} else if sl.Parallelism.TP > 0 {
				if sl.Parallelism.PP == 0 {
					sl.Parallelism.PP = 1
				}
				if sl.Parallelism.EP == 0 {
					sl.Parallelism.EP = 1
				}
				if sl.Parallelism.DP == 0 {
					sl.Parallelism.DP = 1
				}
			}
		}
	}
}
