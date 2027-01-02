// SPDX-License-Identifier: Apache-2.0

// Package router implements the Layer-2 L7 inference router: incremental streaming
// SSE parsing, 64-shard bounded cryptographic KV-prefix affinity indexing,
// composite queue/KV/cost scoring with delta reconciliation and P2C tie-breaking,
// strict two-phase pre/post-commit SSE proxying, and isolated admin observability.
package router

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

// Proxy, SSE, and header constants.
const (
	MaxSSELineBytes        int = 2 << 20   // 2 MiB hard single-line SSE cap (TRAP-03)
	DefaultProxyBufferSize int = 32 * 1024 // Fixed 32 KiB sync.Pool buffer size (TRAP-02)

	maxPreCommitBufferBytes int = 4 << 20  // 4 MiB cap on pre-commit SSE framing buffer
	maxErrorDrainBytes      int = 16 << 10 // 16 KiB drain bound on non-stalled retry responses
	maxAdminBodyBytes       int = 64 << 10 // 64 KiB cap on mutating admin POST payloads

	HeaderSessionID       = "X-MagicBox-Session-ID"
	HeaderVendorPin       = "X-MagicBox-Vendor"
	HeaderVendorPinAlias  = "X-MBM-Vendor"
	HeaderCanary          = "X-MagicBox-Canary"
	HeaderShadow          = canary.ShadowHeaderName
	HeaderAdminAPIKey     = "X-Admin-API-Key" //nolint:gosec // HTTP header name constant, not a credential.
	HeaderMeshState       = "X-MagicBox-Mesh-State"
	HeaderSelectedNode    = "X-MagicBox-Node"
	HeaderSelectedPool    = "X-MagicBox-Pool"
	HeaderSelectedSlice   = "X-MagicBox-Slice"
	HeaderSelectedVendor  = "X-MagicBox-Vendor"
	HeaderSLATier         = "X-MagicBox-SLA"
	HeaderSLATierAlias    = "X-MagicBox-SLA-Tier"
	HeaderServingRole     = "X-MagicBox-Serving-Role"
	HeaderCanaryRole      = "X-MagicBox-Canary-Role"
	HeaderTenantNamespace = "X-MagicBox-Tenant-Namespace"
	HeaderStrictModel     = "X-MagicBox-Strict-Model"
	HeaderFallbackModel   = "X-MagicBox-Fallback-Model"
	HeaderRecoveryRole    = "X-MagicBox-Recovery-Role"
)

// Sentinel errors returned by router construction and SSE stream parsing.
var (
	ErrNoConfig        = errors.New("router: nil mesh config")
	ErrSSELineTooLong  = errors.New("router: sse line exceeds maximum length")
	ErrPreCommitBuffer = errors.New("router: pre-commit sse buffer exceeded")
)

// BlockHash is a chained 128-bit truncated SHA-256 prefix block digest.
type BlockHash [16]byte

// PrefixIndex is a 64-shard bounded LRU-TTL prefix cache with O(1) generation invalidation.
type PrefixIndex interface {
	ExtractKeys(endpointKind, modelID string, reqBody []byte) []BlockHash
	ExtractKeysWithNamespace(tenantNS, endpointKind, modelID string, reqBody []byte) []BlockHash
	Lookup(keys []BlockHash, candidateSliceIDs []string) map[string]float64
	Record(sliceID string, keys []BlockHash)
	EvictKeysForSlice(sliceID string, keys []BlockHash)
	BumpSliceGeneration(sliceID string)
	Size() int
	Start(ctx context.Context)
	Close() error
}

// OperationalState captures the live operational readiness state of the mesh router.
type OperationalState string

const (
	OpStateLoading  OperationalState = "LOADING"
	OpStateEmpty    OperationalState = "EMPTY_NO_HEALTHY_BACKENDS"
	OpStateDegraded OperationalState = "DEGRADED"
	OpStateSteady   OperationalState = "STEADY"
	OpStateDraining OperationalState = "DRAINING"
)

// Candidate represents one addressable slice together with its owning pool and physical node.
type Candidate struct {
	Pool  planner.PoolConfig
	Slice planner.SliceConfig
	Node  planner.NodeConfig
}

// ScoredCandidate records the composite routing score and normalized factors for one candidate.
type ScoredCandidate struct {
	Candidate      Candidate
	Score          float64
	PrefixMatch    float64
	NormQueueDepth float64
	NormCostTier   float64
	NormLatency    float64
	EffectiveQueue float64
	KVUsage        float64
	Degraded       bool
	Saturated      bool
	HardCapped     bool
	RejectReason   string
}

// ProxyStats exposes live atomic counters for data-plane proxying and safety rejections.
type ProxyStats struct {
	TotalRequests       int64            `json:"total_requests"`
	ActiveStreams       int64            `json:"active_streams"`
	PreFirstByteRetries int64            `json:"pre_first_byte_retries"`
	PostFirstByteAborts int64            `json:"post_first_byte_aborts"`
	ClientCancellations int64            `json:"client_cancellations"`
	Rejected503         int64            `json:"rejected_503"`
	Rejected429         int64            `json:"rejected_429"`
	Rejected413         int64            `json:"rejected_413"`
	ModelFallbacks      int64            `json:"model_fallbacks"`
	PriorityShed429     map[string]int64 `json:"priority_shed_429,omitempty"`
}

// Router serves the physically isolated Data Plane and Admin Plane HTTP handlers.
type Router interface {
	DataHandler() http.Handler  // /v1/models, /v1/models/{id}, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/messages, /v1/messages/count_tokens, /healthz, /readyz
	AdminHandler() http.Handler // /healthz, /readyz, /metrics, /admin/v1/state, /admin/v1/drain, /admin/v1/reload, /admin/v1/breaker/*, /admin/v1/canary/*
	MarkReady()
	Reload(newCfg *planner.MeshConfig) error
	OperationalState() OperationalState
	Start(ctx context.Context)
	BeginDrain()
	IsDraining() bool
	Stats() ProxyStats
	Close() error
}

// Dependencies wires Layer-0/Layer-1 collaborators and optional test hooks into NewRouter.
type Dependencies struct {
	Config             *planner.MeshConfig
	ConfigPath         string   // Optional: mesh.yaml path used by POST /admin/v1/reload with empty body
	NodeFragments      []string // Optional: --node-fragment paths merged with ConfigPath on reload
	Metrics            telemetry.MetricsStore
	Breakers           breaker.BreakerController
	Canaries           canary.CanaryController
	Recovery           *recovery.TierManager       // Optional: defaults to recovery.NewTierManager
	Prefix             PrefixIndex                 // Optional: defaults to NewShardedPrefixIndex
	Transport          *http.Transport             // Optional: defaults to tuned streaming Transport (DisableCompression: true)
	LookupIPAddr       planner.LookupIPAddrFunc    // Optional: custom DNS resolver for safe egress dialer tests
	Clock              func() time.Time            // Optional: defaults to time.Now
	RandIntN           func(int) int               // Optional: deterministic P2C injection for tests
	EnvLookup          func(string) (string, bool) // Optional: defaults to os.LookupEnv
	PrefixSeed         []byte                      // Optional: deterministic prefix hash seed for tests
	OnSliceSleepChange func(sliceID string, sleeping bool)
}
