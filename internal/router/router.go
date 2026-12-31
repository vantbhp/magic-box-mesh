// SPDX-License-Identifier: Apache-2.0

package router

import (
	"context"
	"math/rand/v2"
	"net"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

const (
	defaultConnectTimeoutMs    = 2000
	defaultRespHeaderTimeoutMs = 15000
	defaultDownstreamWriteMs   = 15000
	defaultTTFTTimeoutMs       = 30000
	defaultTBTTimeoutMs        = 5000
	defaultPreFirstByteRetries = 2
	defaultModelCreatedEpoch   = 1700000000
)

var _ Router = (*meshRouter)(nil)

type proxyStatsCounters struct {
	totalRequests       atomic.Int64
	activeStreams       atomic.Int64
	preFirstByteRetries atomic.Int64
	postFirstByteAborts atomic.Int64
	clientCancellations atomic.Int64
	rejected503         atomic.Int64
	rejected413         atomic.Int64
}

type meshRouter struct {
	cfg        *planner.MeshConfig
	metrics    telemetry.MetricsStore
	breakers   breaker.BreakerController
	canaries   canary.CanaryController
	prefix     PrefixIndex
	httpClient *http.Client
	transport  *http.Transport
	clock      func() time.Time
	randIntN   func(int) int
	envLookup  func(string) (string, bool)

	// Immutable routing index built during NewRouter.
	nodesByID       map[string]planner.NodeConfig
	poolsByID       map[string]planner.PoolConfig
	modelsByID      map[string]planner.ModelConfig
	aliasToModel    map[string]string
	modelCandidates map[string][]Candidate
	poolCandidates  map[string][]Candidate
	poolSliceIDs    map[string][]string
	sliceAdapters   map[string]planner.TelemetryAdapter
	allSliceIDs     []string
	sortedModels    []planner.ModelConfig
	admissionMu     map[string]*sync.Mutex

	ready    atomic.Bool
	draining atomic.Bool
	reqSeq   atomic.Uint64
	stats    proxyStatsCounters

	dataMux  *http.ServeMux
	adminMux *http.ServeMux

	lifeMu    sync.Mutex
	closed    bool
	closeOnce sync.Once
}

func blockUpstreamRedirects(_ *http.Request, _ []*http.Request) error {
	return http.ErrUseLastResponse
}

func defaultRandIntN(n int) int {
	if n <= 1 {
		return 0
	}
	// #nosec G404 -- non-cryptographic Power-of-Two Choices load-balancing tie-break
	return rand.IntN(n)
}

// NewRouter constructs the Layer-2 L7 Router wiring isolated Data/Admin handlers,
// prefix caching, circuit breaker / canary invalidation hooks, and streaming transport.
func NewRouter(deps Dependencies) (Router, error) {
	if deps.Config == nil {
		return nil, ErrNoConfig
	}

	cfg := deps.Config
	clock := deps.Clock
	if clock == nil {
		clock = time.Now
	}
	randIntN := deps.RandIntN
	if randIntN == nil {
		randIntN = defaultRandIntN
	}
	envLookup := deps.EnvLookup
	if envLookup == nil {
		envLookup = os.LookupEnv
	}

	prefixIdx := deps.Prefix
	if prefixIdx == nil {
		norm := cfg.Routing.Normalization
		ttl := time.Duration(norm.PrefixCacheTTLSec) * time.Second
		prefixIdx = NewShardedPrefixIndexWithSeed(
			norm.PrefixBlockBytes,
			norm.PrefixMaxBlocks,
			norm.PrefixMinBlocks,
			norm.PrefixCacheCapacity,
			ttl,
			clock,
			deps.PrefixSeed,
		)
	}

	var tr *http.Transport
	if deps.Transport != nil {
		tr = deps.Transport.Clone()
		tr.DisableCompression = true
	} else {
		connectMs := cfg.Routing.UpstreamConnectTimeoutMs
		if connectMs <= 0 {
			connectMs = defaultConnectTimeoutMs
		}
		headerMs := cfg.Routing.UpstreamResponseHeaderTimeoutMs
		if headerMs <= 0 {
			headerMs = defaultRespHeaderTimeoutMs
		}
		tr = &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: (&net.Dialer{
				Timeout:   time.Duration(connectMs) * time.Millisecond,
				KeepAlive: 30 * time.Second,
			}).DialContext,
			ResponseHeaderTimeout: time.Duration(headerMs) * time.Millisecond,
			MaxIdleConns:          256,
			MaxIdleConnsPerHost:   64,
			IdleConnTimeout:       90 * time.Second,
			DisableCompression:    true,
			ForceAttemptHTTP2:     false,
		}
	}

	rt := &meshRouter{
		cfg:        cfg,
		metrics:    deps.Metrics,
		breakers:   deps.Breakers,
		canaries:   deps.Canaries,
		prefix:     prefixIdx,
		transport:  tr,
		httpClient: &http.Client{Transport: tr, CheckRedirect: blockUpstreamRedirects},
		clock:      clock,
		randIntN:   randIntN,
		envLookup:  envLookup,

		nodesByID:       make(map[string]planner.NodeConfig, len(cfg.Nodes)),
		poolsByID:       make(map[string]planner.PoolConfig, len(cfg.Pools)),
		modelsByID:      make(map[string]planner.ModelConfig, len(cfg.Models)),
		aliasToModel:    make(map[string]string),
		modelCandidates: make(map[string][]Candidate, len(cfg.Models)),
		poolCandidates:  make(map[string][]Candidate, len(cfg.Pools)),
		poolSliceIDs:    make(map[string][]string, len(cfg.Pools)),
		sliceAdapters:   make(map[string]planner.TelemetryAdapter),
		admissionMu:     make(map[string]*sync.Mutex, len(cfg.Models)),
	}

	rt.buildIndexes()

	// TRAP-06 & TRAP-07: Wire O(1) generation invalidation on circuit breaker trip and canary rollback.
	if rt.breakers != nil && rt.prefix != nil {
		rt.breakers.SetOnTrip(func(sliceID, _ string) {
			rt.prefix.BumpSliceGeneration(sliceID)
		})
	}
	if rt.canaries != nil && rt.prefix != nil {
		rt.canaries.SetOnRollback(func(_, canaryPoolID, _ string) {
			for _, sid := range rt.poolSliceIDs[canaryPoolID] {
				rt.prefix.BumpSliceGeneration(sid)
			}
		})
	}

	rt.dataMux = rt.buildDataMux()
	rt.adminMux = rt.buildAdminMux()

	return rt, nil
}

func (rt *meshRouter) buildIndexes() {
	for _, n := range rt.cfg.Nodes {
		rt.nodesByID[n.NodeID] = n
	}

	seenSlices := make(map[string]bool)
	for _, p := range rt.cfg.Pools {
		rt.poolsByID[p.PoolID] = p
		cands := make([]Candidate, 0, len(p.Slices))
		sids := make([]string, 0, len(p.Slices))
		for _, sl := range p.Slices {
			node := rt.nodesByID[sl.NodeID]
			cands = append(cands, Candidate{
				Pool:  p,
				Slice: sl,
				Node:  node,
			})
			sids = append(sids, sl.SliceID)
			rt.sliceAdapters[sl.SliceID] = sl.TelemetryAdapter
			if !seenSlices[sl.SliceID] {
				seenSlices[sl.SliceID] = true
				rt.allSliceIDs = append(rt.allSliceIDs, sl.SliceID)
			}
		}
		rt.poolCandidates[p.PoolID] = cands
		rt.poolSliceIDs[p.PoolID] = sids
	}

	for _, m := range rt.cfg.Models {
		rt.modelsByID[m.ModelID] = m
		rt.aliasToModel[m.ModelID] = m.ModelID
		for _, alias := range m.Aliases {
			if alias != "" {
				rt.aliasToModel[alias] = m.ModelID
			}
		}
		var cands []Candidate
		for _, pid := range m.PoolIDs {
			cands = append(cands, rt.poolCandidates[pid]...)
		}
		rt.modelCandidates[m.ModelID] = cands
		rt.admissionMu[m.ModelID] = &sync.Mutex{}
	}

	// Support minimal configs where pools declare model_id without a separate models[] entry.
	for _, p := range rt.cfg.Pools {
		if p.ModelID == "" {
			continue
		}
		if _, exists := rt.modelsByID[p.ModelID]; exists {
			continue
		}
		rt.modelCandidates[p.ModelID] = append(rt.modelCandidates[p.ModelID], rt.poolCandidates[p.PoolID]...)
		rt.aliasToModel[p.ModelID] = p.ModelID
		if _, hasMu := rt.admissionMu[p.ModelID]; !hasMu {
			rt.admissionMu[p.ModelID] = &sync.Mutex{}
		}
	}

	if len(rt.cfg.Models) > 0 {
		rt.sortedModels = make([]planner.ModelConfig, len(rt.cfg.Models))
		copy(rt.sortedModels, rt.cfg.Models)
	} else {
		for modelID := range rt.modelCandidates {
			rt.sortedModels = append(rt.sortedModels, planner.ModelConfig{ModelID: modelID})
		}
	}
	slices.SortFunc(rt.sortedModels, func(a, b planner.ModelConfig) int {
		return strings.Compare(a.ModelID, b.ModelID)
	})
}

func (rt *meshRouter) buildDataMux() *http.ServeMux {
	mux := http.NewServeMux()
	// TRAP-08: DataHandler strictly serves ONLY health/readiness and /v1/* inference endpoints.
	// /metrics and /admin/* are NOT registered here and therefore return HTTP 404.
	mux.HandleFunc("GET /healthz", rt.handleHealthz)
	mux.HandleFunc("GET /readyz", rt.handleReadyz)
	mux.HandleFunc("GET /v1/models", rt.handleModels)
	mux.HandleFunc("POST /v1/chat/completions", rt.handleInference("chat"))
	mux.HandleFunc("POST /v1/completions", rt.handleInference("comp"))
	mux.HandleFunc("POST /v1/embeddings", rt.handleInference("embed"))
	mux.HandleFunc("POST /v1/messages", rt.handleInference("messages"))
	return mux
}

func (rt *meshRouter) handleModels(w http.ResponseWriter, r *http.Request) {
	if !rt.authorizeDataPlane(w, r) {
		return
	}
	opState := rt.OperationalState()
	if opState == OpStateLoading || opState == OpStateDraining || opState == OpStateEmpty {
		rt.stats.rejected503.Add(1)
		w.Header().Set("Retry-After", "2")
		w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "mesh_not_ready",
			"mesh router is not ready to serve requests")
		return
	}

	items := make([]map[string]any, 0, len(rt.sortedModels))
	for _, m := range rt.sortedModels {
		items = append(items, map[string]any{
			"id":       m.ModelID,
			"object":   "model",
			"created":  defaultModelCreatedEpoch,
			"owned_by": "magic-box-mesh",
		})
	}
	w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   items,
	})
}

func (rt *meshRouter) DataHandler() http.Handler {
	return rt.dataMux
}

func (rt *meshRouter) AdminHandler() http.Handler {
	return rt.adminMux
}

func (rt *meshRouter) MarkReady() {
	rt.ready.Store(true)
}

func (rt *meshRouter) BeginDrain() {
	rt.draining.Store(true)
}

func (rt *meshRouter) IsDraining() bool {
	return rt.draining.Load()
}

func (rt *meshRouter) OperationalState() OperationalState {
	if rt.draining.Load() {
		return OpStateDraining
	}
	if !rt.ready.Load() {
		return OpStateLoading
	}
	if len(rt.allSliceIDs) == 0 {
		return OpStateEmpty
	}

	now := rt.clock()
	telemetryEnabled := rt.cfg.Telemetry.Enabled == nil || *rt.cfg.Telemetry.Enabled

	eligible := 0
	degraded := false

	for _, sid := range rt.allSliceIDs {
		if rt.breakers != nil {
			if st, ok := rt.breakers.Status(sid); ok {
				switch st.State {
				case breaker.StateClosed:
					eligible++
				case breaker.StateHalfOpen:
					eligible++
					degraded = true
				case breaker.StateOpen, breaker.StateDraining:
					degraded = true
				default:
					degraded = true
				}
			} else {
				eligible++
			}
		} else {
			eligible++
		}

		if rt.metrics != nil && telemetryEnabled {
			adapter := rt.sliceAdapters[sid]
			if adapter != "" && adapter != planner.AdapterPassiveOnly {
				if !rt.metrics.IsFresh(sid, now) {
					degraded = true
				}
			}
		}
	}

	if rt.canaries != nil {
		for _, exp := range rt.canaries.SnapshotAll() {
			if exp.State == canary.StateRolledBack {
				degraded = true
				break
			}
		}
	}

	if eligible == 0 {
		return OpStateEmpty
	}
	if degraded {
		return OpStateDegraded
	}
	return OpStateSteady
}

func (rt *meshRouter) Start(ctx context.Context) {
	rt.lifeMu.Lock()
	closed := rt.closed
	rt.lifeMu.Unlock()
	if closed {
		return
	}
	if rt.prefix != nil {
		rt.prefix.Start(ctx)
	}
}

func (rt *meshRouter) Stats() ProxyStats {
	return ProxyStats{
		TotalRequests:       rt.stats.totalRequests.Load(),
		ActiveStreams:       rt.stats.activeStreams.Load(),
		PreFirstByteRetries: rt.stats.preFirstByteRetries.Load(),
		PostFirstByteAborts: rt.stats.postFirstByteAborts.Load(),
		ClientCancellations: rt.stats.clientCancellations.Load(),
		Rejected503:         rt.stats.rejected503.Load(),
		Rejected413:         rt.stats.rejected413.Load(),
	}
}

func (rt *meshRouter) Close() error {
	var closeErr error
	rt.closeOnce.Do(func() {
		rt.lifeMu.Lock()
		rt.closed = true
		rt.lifeMu.Unlock()

		rt.draining.Store(true)
		if rt.prefix != nil {
			closeErr = rt.prefix.Close()
		}
		if rt.transport != nil {
			rt.transport.CloseIdleConnections()
		}
	})
	return closeErr
}

func (rt *meshRouter) resolveModelCandidates(reqModel string) (string, []Candidate, bool) {
	logicalID, ok := rt.aliasToModel[reqModel]
	if !ok {
		return "", nil, false
	}
	cands, ok := rt.modelCandidates[logicalID]
	return logicalID, cands, ok
}

func (rt *meshRouter) modelAdmissionMutex(logicalModelID string) *sync.Mutex {
	if mu, ok := rt.admissionMu[logicalModelID]; ok {
		return mu
	}
	return &sync.Mutex{}
}

func (rt *meshRouter) resolveWeights(logicalModelID, slaHeader string) planner.ScoreWeights {
	tier := normalizeSLATier(slaHeader)
	if tier == "" {
		if m, ok := rt.modelsByID[logicalModelID]; ok {
			tier = m.DefaultSLATier
		}
	}
	if tier != "" && rt.cfg.Routing.SLATierWeightOverrides != nil {
		if override, ok := rt.cfg.Routing.SLATierWeightOverrides[tier]; ok {
			return override
		}
	}
	return rt.cfg.Routing.Weights
}

func normalizeSLATier(raw string) planner.SLATier {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case string(planner.SLARealtime):
		return planner.SLARealtime
	case string(planner.SLAStandard):
		return planner.SLAStandard
	case string(planner.SLABatch):
		return planner.SLABatch
	default:
		return ""
	}
}

func (rt *meshRouter) requestedVendorPin(r *http.Request) (planner.Vendor, bool) {
	headerName := rt.cfg.Routing.VendorPinHeader
	if headerName == "" {
		headerName = HeaderVendorPin
	}
	raw := strings.TrimSpace(r.Header.Get(headerName))
	if raw == "" && !strings.EqualFold(headerName, HeaderVendorPinAlias) {
		raw = strings.TrimSpace(r.Header.Get(HeaderVendorPinAlias))
	}
	if raw == "" {
		return "", false
	}
	return normalizeVendorHeader(raw), true
}

func normalizeVendorHeader(raw string) planner.Vendor {
	clean := strings.ToLower(strings.TrimSpace(raw))
	clean = strings.ReplaceAll(clean, "-", "_")
	switch clean {
	case "nvidia":
		return planner.VendorNVIDIA
	case "amd":
		return planner.VendorAMD
	case "aws_neuron", "aws_trainium", "trainium", "neuron":
		return planner.VendorAWSNeuron
	case "google_tpu", "tpu":
		return planner.VendorGoogleTPU
	default:
		return planner.Vendor(clean)
	}
}

func (rt *meshRouter) stickySessionHeader() string {
	if rt.cfg.Routing.StickySessionHeader != "" {
		return rt.cfg.Routing.StickySessionHeader
	}
	return HeaderSessionID
}

func (rt *meshRouter) canaryOverrideHeader() string {
	if rt.cfg.Canary.HeaderOverride != "" {
		return rt.cfg.Canary.HeaderOverride
	}
	return HeaderCanary
}

func (rt *meshRouter) maxBodyBytes() int64 {
	if rt.cfg.Routing.MaxRequestBodyBytes > 0 {
		return rt.cfg.Routing.MaxRequestBodyBytes
	}
	return planner.DefaultMaxBodyBytes
}

func (rt *meshRouter) maxPreFirstByteRetries() int {
	if rt.cfg.Routing.MaxPreFirstByteRetries > 0 {
		return rt.cfg.Routing.MaxPreFirstByteRetries
	}
	return defaultPreFirstByteRetries
}

func (rt *meshRouter) ttftTimeout() time.Duration {
	if rt.cfg.CircuitBreaker.TTFTTimeoutMs > 0 {
		return time.Duration(rt.cfg.CircuitBreaker.TTFTTimeoutMs) * time.Millisecond
	}
	return time.Duration(defaultTTFTTimeoutMs) * time.Millisecond
}

func (rt *meshRouter) tbtTimeout() time.Duration {
	if rt.cfg.CircuitBreaker.MaxTBTStallMs > 0 {
		return time.Duration(rt.cfg.CircuitBreaker.MaxTBTStallMs) * time.Millisecond
	}
	return time.Duration(defaultTBTTimeoutMs) * time.Millisecond
}

func (rt *meshRouter) downstreamWriteTimeout() time.Duration {
	if rt.cfg.Routing.DownstreamWriteTimeoutMs > 0 {
		return time.Duration(rt.cfg.Routing.DownstreamWriteTimeoutMs) * time.Millisecond
	}
	return time.Duration(defaultDownstreamWriteMs) * time.Millisecond
}
