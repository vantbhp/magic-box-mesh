// SPDX-License-Identifier: Apache-2.0

package router

import (
	"context"
	"fmt"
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
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

const (
	defaultConnectTimeoutMs    = 2000
	defaultRespHeaderTimeoutMs = 15000
	maxRespHeaderTimeoutMs     = 300000
	defaultDownstreamWriteMs   = 15000
	defaultTTFTTimeoutMs       = 30000
	defaultTBTTimeoutMs        = 5000
	defaultBodyReadTimeout     = 30 * time.Second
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
	rejected429         atomic.Int64
	rejected413         atomic.Int64
	modelFallbacks      atomic.Int64
	shed429Realtime     atomic.Int64
	shed429Standard     atomic.Int64
	shed429Batch        atomic.Int64
}

type transportSpec struct {
	connectTimeout       time.Duration
	respHeaderTimeout    time.Duration
	allowedCIDRs         []string
	allowedEgressDomains []string
}

func (a transportSpec) equal(b transportSpec) bool {
	return a.connectTimeout == b.connectTimeout &&
		a.respHeaderTimeout == b.respHeaderTimeout &&
		slices.Equal(a.allowedCIDRs, b.allowedCIDRs) &&
		slices.Equal(a.allowedEgressDomains, b.allowedEgressDomains)
}

func effectiveConnectTimeout(cfg *planner.MeshConfig) time.Duration {
	connectMs := defaultConnectTimeoutMs
	if cfg != nil && cfg.Routing.UpstreamConnectTimeoutMs > 0 {
		connectMs = cfg.Routing.UpstreamConnectTimeoutMs
	}
	return time.Duration(connectMs) * time.Millisecond
}

// effectiveResponseHeaderTimeout synchronizes the upstream http.Transport
// ResponseHeaderTimeout with the maximum configured pool or slice TTFT timeout
// (e.g. serverless GPU 0->1 cold-start), bounded at 300s (300000ms).
func effectiveResponseHeaderTimeout(cfg *planner.MeshConfig) time.Duration {
	headerMs := defaultRespHeaderTimeoutMs
	if cfg != nil && cfg.Routing.UpstreamResponseHeaderTimeoutMs > 0 {
		headerMs = cfg.Routing.UpstreamResponseHeaderTimeoutMs
	}
	if cfg != nil {
		for _, p := range cfg.Pools {
			if p.TTFTTimeoutMs > headerMs {
				headerMs = p.TTFTTimeoutMs
			}
			for _, sl := range p.Slices {
				if sl.TTFTTimeoutMs > headerMs {
					headerMs = sl.TTFTTimeoutMs
				}
			}
		}
	}
	if headerMs > maxRespHeaderTimeoutMs {
		headerMs = maxRespHeaderTimeoutMs
	}
	return time.Duration(headerMs) * time.Millisecond
}

func buildTransportSpec(cfg *planner.MeshConfig) transportSpec {
	var cidrs, egress []string
	if cfg != nil {
		cidrs = slices.Clone(cfg.Network.AllowedCIDRs)
		egress = slices.Clone(cfg.Network.AllowedEgressDomains)
	}
	return transportSpec{
		connectTimeout:       effectiveConnectTimeout(cfg),
		respHeaderTimeout:    effectiveResponseHeaderTimeout(cfg),
		allowedCIDRs:         cidrs,
		allowedEgressDomains: egress,
	}
}

// routingSnapshot is an immutable snapshot of the active MeshConfig and all
// pre-built routing lookup tables. Hot-reload swaps the atomic.Pointer atomically
// so in-flight SSE streams finish on their original snapshot with zero races.
type routingSnapshot struct {
	cfg              *planner.MeshConfig
	meshConfigSHA256 string
	nodesByID        map[string]planner.NodeConfig
	poolsByID        map[string]planner.PoolConfig
	modelsByID       map[string]planner.ModelConfig
	aliasToModel     map[string]string
	modelCandidates  map[string][]Candidate
	poolCandidates   map[string][]Candidate
	poolSliceIDs     map[string][]string
	sliceAdapters    map[string]planner.TelemetryAdapter
	allSliceIDs      []string
	sortedModels     []planner.ModelConfig
	transportMeta    transportSpec
	transport        *http.Transport
	httpClient       *http.Client
}

type breakerSyncer interface {
	SyncSlices(
		cfg planner.CircuitBreakerConfig,
		sliceIDs []string,
		targets map[string]breaker.ProbeTarget,
		topo map[string]breaker.SliceTopology,
	)
}

type telemetrySyncer interface {
	SyncPools(cfg planner.TelemetryConfig, pools []planner.PoolConfig)
}

type telemetryNetworkSyncer interface {
	SyncNetworkPolicy(allowedCIDRs, allowedEgressDomains []string)
}

type canarySyncer interface {
	SyncConfig(cfg planner.CanaryConfig)
}

type sliceSleepSetter interface {
	SetSliceSleeping(sliceID string, sleeping bool)
}

type meshRouter struct {
	snap          atomic.Pointer[routingSnapshot]
	configPath    string
	nodeFragments []string

	metrics            telemetry.MetricsStore
	breakers           breaker.BreakerController
	canaries           canary.CanaryController
	recovery           *recovery.TierManager
	residency          *ResidencyManager
	onSliceSleepChange func(sliceID string, sleeping bool)
	prefix             PrefixIndex
	baseTransport      *http.Transport
	lookupIPAddr       planner.LookupIPAddrFunc
	retiredTransports  []*http.Transport
	clock              func() time.Time
	randIntN           func(int) int
	envLookup          func(string) (string, bool)

	// Per-model admission mutexes preserved across hot-reload snapshots.
	admissionMapMu sync.RWMutex
	admissionMu    map[string]*sync.Mutex

	// Optional override for slow-body read deadline (for deterministic unit tests).
	bodyReadTimeoutOverride time.Duration

	reloadMu    sync.Mutex
	reloadCount atomic.Int64

	ready    atomic.Bool
	draining atomic.Bool
	reqSeq   atomic.Uint64
	shadowRR atomic.Int32
	stats    proxyStatsCounters

	dataMux  *http.ServeMux
	adminMux *http.ServeMux

	lifeMu    sync.Mutex
	started   bool
	closed    bool
	bgCancel  context.CancelFunc
	bgWG      sync.WaitGroup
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
// atomic hot-reloadable routing snapshots, prefix caching, circuit breaker / canary
// invalidation hooks, and streaming transport.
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

	var baseTr *http.Transport
	if deps.Transport != nil {
		baseTr = deps.Transport.Clone()
	}

	recMgr := deps.Recovery
	if recMgr == nil {
		recMgr = recovery.NewTierManager(cfg, clock)
	}
	var fragCopy []string
	if len(deps.NodeFragments) > 0 {
		fragCopy = slices.Clone(deps.NodeFragments)
	}
	rt := &meshRouter{
		configPath:         strings.TrimSpace(deps.ConfigPath),
		nodeFragments:      fragCopy,
		metrics:            deps.Metrics,
		breakers:           deps.Breakers,
		canaries:           deps.Canaries,
		recovery:           recMgr,
		residency:          NewResidencyManager(cfg.Pools, clock),
		onSliceSleepChange: deps.OnSliceSleepChange,
		prefix:             prefixIdx,
		baseTransport:      baseTr,
		lookupIPAddr:       deps.LookupIPAddr,
		clock:              clock,
		randIntN:           randIntN,
		envLookup:          envLookup,
	}

	initSpec := buildTransportSpec(cfg)
	initTr := rt.buildTransport(initSpec)
	initSnap := buildRoutingSnapshot(cfg, initSpec, initTr, &http.Client{
		Transport:     initTr,
		CheckRedirect: blockUpstreamRedirects,
	})
	rt.admissionMu = make(map[string]*sync.Mutex, len(initSnap.modelCandidates))
	for modelID := range initSnap.modelCandidates {
		rt.admissionMu[modelID] = &sync.Mutex{}
	}
	rt.snap.Store(initSnap)

	for _, sid := range rt.residency.SleepingSliceIDs() {
		rt.notifySliceSleep(sid, true)
	}

	// TRAP-06 & TRAP-07: Wire O(1) generation invalidation on circuit breaker trip and canary rollback.
	if rt.breakers != nil && rt.prefix != nil {
		rt.breakers.SetOnTrip(func(sliceID, _ string) {
			rt.prefix.BumpSliceGeneration(sliceID)
		})
	}
	if rt.canaries != nil && rt.prefix != nil {
		rt.canaries.SetOnRollback(func(_, canaryPoolID, _ string) {
			curSnap := rt.snap.Load()
			if curSnap == nil {
				return
			}
			for _, sid := range curSnap.poolSliceIDs[canaryPoolID] {
				rt.prefix.BumpSliceGeneration(sid)
			}
		})
	}

	rt.dataMux = rt.buildDataMux()
	rt.adminMux = rt.buildAdminMux()

	return rt, nil
}

func (rt *meshRouter) buildTransport(spec transportSpec) *http.Transport {
	baseDialer := &net.Dialer{
		Timeout:   spec.connectTimeout,
		KeepAlive: 30 * time.Second,
	}
	safeDial := planner.NewSafeDialContext(
		baseDialer,
		spec.allowedCIDRs,
		spec.allowedEgressDomains,
		rt.lookupIPAddr,
	)

	if rt.baseTransport != nil {
		tr := rt.baseTransport.Clone()
		tr.DisableCompression = true
		if tr.DialContext == nil {
			tr.DialContext = safeDial
		}
		if tr.ResponseHeaderTimeout == 0 {
			tr.ResponseHeaderTimeout = spec.respHeaderTimeout
		}
		return tr
	}

	return &http.Transport{
		Proxy:                 nil,
		DialContext:           safeDial,
		ResponseHeaderTimeout: spec.respHeaderTimeout,
		MaxIdleConns:          256,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       90 * time.Second,
		DisableCompression:    true,
		ForceAttemptHTTP2:     false,
	}
}

func buildRoutingSnapshot(
	cfg *planner.MeshConfig,
	trSpec transportSpec,
	tr *http.Transport,
	client *http.Client,
) *routingSnapshot {
	snap := &routingSnapshot{
		cfg:              cfg,
		meshConfigSHA256: recovery.ComputeMeshConfigSHA256(cfg),
		nodesByID:        make(map[string]planner.NodeConfig, len(cfg.Nodes)),
		poolsByID:        make(map[string]planner.PoolConfig, len(cfg.Pools)),
		modelsByID:       make(map[string]planner.ModelConfig, len(cfg.Models)),
		aliasToModel:     make(map[string]string),
		modelCandidates:  make(map[string][]Candidate, len(cfg.Models)),
		poolCandidates:   make(map[string][]Candidate, len(cfg.Pools)),
		poolSliceIDs:     make(map[string][]string, len(cfg.Pools)),
		sliceAdapters:    make(map[string]planner.TelemetryAdapter),
		transportMeta:    trSpec,
		transport:        tr,
		httpClient:       client,
	}

	for _, n := range cfg.Nodes {
		snap.nodesByID[n.NodeID] = n
	}

	seenSlices := make(map[string]bool)
	for _, p := range cfg.Pools {
		snap.poolsByID[p.PoolID] = p
		cands := make([]Candidate, 0, len(p.Slices))
		sids := make([]string, 0, len(p.Slices))
		for _, sl := range p.Slices {
			node := snap.nodesByID[sl.NodeID]
			cands = append(cands, Candidate{
				Pool:  p,
				Slice: sl,
				Node:  node,
			})
			sids = append(sids, sl.SliceID)
			snap.sliceAdapters[sl.SliceID] = sl.TelemetryAdapter
			if !seenSlices[sl.SliceID] {
				seenSlices[sl.SliceID] = true
				snap.allSliceIDs = append(snap.allSliceIDs, sl.SliceID)
			}
		}
		snap.poolCandidates[p.PoolID] = cands
		snap.poolSliceIDs[p.PoolID] = sids
	}

	for _, m := range cfg.Models {
		snap.modelsByID[m.ModelID] = m
		snap.aliasToModel[m.ModelID] = m.ModelID
		for _, alias := range m.Aliases {
			if alias != "" {
				snap.aliasToModel[alias] = m.ModelID
			}
		}
		var cands []Candidate
		for _, pid := range m.PoolIDs {
			cands = append(cands, snap.poolCandidates[pid]...)
		}
		snap.modelCandidates[m.ModelID] = cands
	}

	// Support minimal configs where pools declare model_id without a separate models[] entry.
	for _, p := range cfg.Pools {
		if p.ModelID == "" {
			continue
		}
		if _, exists := snap.modelsByID[p.ModelID]; exists {
			continue
		}
		snap.modelCandidates[p.ModelID] = append(snap.modelCandidates[p.ModelID], snap.poolCandidates[p.PoolID]...)
		snap.aliasToModel[p.ModelID] = p.ModelID
	}

	if len(cfg.Models) > 0 {
		snap.sortedModels = make([]planner.ModelConfig, len(cfg.Models))
		copy(snap.sortedModels, cfg.Models)
	} else {
		for modelID := range snap.modelCandidates {
			snap.sortedModels = append(snap.sortedModels, planner.ModelConfig{ModelID: modelID})
		}
	}
	slices.SortFunc(snap.sortedModels, func(a, b planner.ModelConfig) int {
		return strings.Compare(a.ModelID, b.ModelID)
	})

	return snap
}

// Reload validates newCfg completely and atomically swaps the active routing snapshot
// without interrupting in-flight SSE streams. Invalid configs are rejected untouched.
func (rt *meshRouter) Reload(newCfg *planner.MeshConfig) error {
	if newCfg == nil {
		return ErrNoConfig
	}

	violations := planner.Validate(newCfg)
	var errMsgs []string
	for _, v := range violations {
		if v.Severity == planner.SeverityError {
			errMsgs = append(errMsgs, fmt.Sprintf("%s [%s]: %s", v.Code, v.Scope, v.Message))
		}
	}
	if len(errMsgs) > 0 {
		return fmt.Errorf("reload rejected (%d validation error(s)): %s", len(errMsgs), strings.Join(errMsgs, "; "))
	}

	rt.reloadMu.Lock()
	defer rt.reloadMu.Unlock()

	oldSnap := rt.snap.Load()
	newSpec := buildTransportSpec(newCfg)
	var (
		newTr     *http.Transport
		newClient *http.Client
		retiredTr *http.Transport
	)
	if oldSnap != nil && oldSnap.transport != nil && oldSnap.httpClient != nil && oldSnap.transportMeta.equal(newSpec) {
		newTr = oldSnap.transport
		newClient = oldSnap.httpClient
	} else {
		newTr = rt.buildTransport(newSpec)
		newClient = &http.Client{
			Transport:     newTr,
			CheckRedirect: blockUpstreamRedirects,
		}
		if oldSnap != nil && oldSnap.transport != nil {
			retiredTr = oldSnap.transport
		}
	}

	newSnap := buildRoutingSnapshot(newCfg, newSpec, newTr, newClient)

	// Ensure per-model admission mutexes exist before publishing newSnap.
	rt.admissionMapMu.Lock()
	for modelID := range newSnap.modelCandidates {
		if _, exists := rt.admissionMu[modelID]; !exists {
			rt.admissionMu[modelID] = &sync.Mutex{}
		}
	}
	rt.admissionMapMu.Unlock()

	// Synchronize Layer-1 collaborators for any newly added slices/experiments before swap.
	if syncer, ok := rt.breakers.(breakerSyncer); ok {
		var targets map[string]breaker.ProbeTarget
		if newCfg.CircuitBreaker.HalfOpenProbe.Enabled == nil || *newCfg.CircuitBreaker.HalfOpenProbe.Enabled {
			targets = breaker.ProbeTargetsFromConfig(newCfg)
		}
		topo := breaker.SliceTopologyFromPools(newCfg.Pools)
		syncer.SyncSlices(newCfg.CircuitBreaker, newSnap.allSliceIDs, targets, topo)
	}
	if netSyncer, ok := rt.metrics.(telemetryNetworkSyncer); ok {
		netSyncer.SyncNetworkPolicy(newCfg.Network.AllowedCIDRs, newCfg.Network.AllowedEgressDomains)
	}
	if syncer, ok := rt.metrics.(telemetrySyncer); ok {
		syncer.SyncPools(newCfg.Telemetry, newCfg.Pools)
	}
	if syncer, ok := rt.canaries.(canarySyncer); ok {
		syncer.SyncConfig(newCfg.Canary)
	}
	if rt.residency != nil {
		sleeping := rt.residency.SyncPools(newCfg.Pools)
		for _, sid := range sleeping {
			rt.notifySliceSleep(sid, true)
		}
	}
	if rt.recovery != nil {
		rt.recovery.SyncConfig(newCfg)
	}

	rt.snap.Store(newSnap)
	if retiredTr != nil {
		// CloseIdleConnections only closes idle keep-alive sockets; in-flight streams
		// bound to the previous snapshot continue uninterrupted.
		retiredTr.CloseIdleConnections()
		rt.lifeMu.Lock()
		rt.retiredTransports = append(rt.retiredTransports, retiredTr)
		rt.lifeMu.Unlock()
	}
	rt.reloadCount.Add(1)
	return nil
}

func (rt *meshRouter) notifySliceSleep(sliceID string, sleeping bool) {
	if rt.breakers != nil {
		rt.breakers.SetSliceSleeping(sliceID, sleeping)
	}
	if rt.onSliceSleepChange != nil {
		rt.onSliceSleepChange(sliceID, sleeping)
	} else if setter, ok := rt.metrics.(sliceSleepSetter); ok {
		setter.SetSliceSleeping(sliceID, sleeping)
	}
}

func (rt *meshRouter) buildDataMux() *http.ServeMux {
	mux := http.NewServeMux()
	// TRAP-08: DataHandler strictly serves ONLY health/readiness and /v1/* inference endpoints.
	// /metrics and /admin/* are NOT registered here and therefore return HTTP 404.
	mux.HandleFunc("GET /healthz", rt.handleHealthz)
	mux.HandleFunc("GET /readyz", rt.handleReadyz)
	mux.HandleFunc("GET /v1/models", rt.handleModels)
	mux.HandleFunc("GET /v1/models/{id}", rt.handleModelByID)
	mux.HandleFunc("POST /v1/chat/completions", rt.handleInference("chat"))
	mux.HandleFunc("POST /v1/completions", rt.handleInference("comp"))
	mux.HandleFunc("POST /v1/embeddings", rt.handleInference("embed"))
	mux.HandleFunc("POST /v1/messages", rt.handleInference("messages"))
	mux.HandleFunc("POST /v1/messages/count_tokens", rt.handleInference("messages_count_tokens"))
	return mux
}

func (rt *meshRouter) modelHealthInfo(snap *routingSnapshot, modelID string) (healthy bool, status string) {
	cands := snap.modelCandidates[modelID]
	if len(cands) == 0 {
		return false, "unavailable"
	}
	healthySlices := 0
	for _, c := range cands {
		if rt.residency != nil && !rt.residency.IsActive(c.Slice.SliceID) {
			continue
		}
		if rt.breakers == nil {
			healthySlices++
			continue
		}
		st, ok := rt.breakers.Status(c.Slice.SliceID)
		if !ok || st.State == breaker.StateClosed || st.State == breaker.StateHalfOpen {
			healthySlices++
		}
	}
	if healthySlices == 0 {
		return false, "unavailable"
	}
	if healthySlices < len(cands) {
		return true, "degraded"
	}
	return true, "available"
}

func (rt *meshRouter) buildModelObject(snap *routingSnapshot, m planner.ModelConfig) map[string]any {
	healthy, status := rt.modelHealthInfo(snap, m.ModelID)
	aliases := m.Aliases
	if aliases == nil {
		aliases = []string{}
	}
	obj := map[string]any{
		"id":       m.ModelID,
		"object":   "model",
		"created":  defaultModelCreatedEpoch,
		"owned_by": "magic-box-mesh",
		"aliases":  aliases,
		"healthy":  healthy,
		"status":   status,
	}
	if len(m.APIProtocols) > 0 {
		obj["api_protocols"] = m.APIProtocols
	}
	return obj
}

func (rt *meshRouter) handleModels(w http.ResponseWriter, r *http.Request) {
	snap := rt.snap.Load()
	if !rt.authorizeDataPlaneWithSnap(w, r, snap) {
		return
	}
	opState := rt.operationalStateWithSnap(snap)
	if opState == OpStateLoading || opState == OpStateDraining || opState == OpStateEmpty {
		rt.stats.rejected503.Add(1)
		w.Header().Set("Retry-After", "2")
		if snap.exposeDebugHeaders() {
			w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
		}
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "mesh_not_ready",
			"mesh router is not ready to serve requests")
		return
	}

	availableOnly := strings.EqualFold(r.URL.Query().Get("available_only"), "true") ||
		r.URL.Query().Get("available_only") == "1"

	items := make([]map[string]any, 0, len(snap.sortedModels))
	for _, m := range snap.sortedModels {
		healthy, _ := rt.modelHealthInfo(snap, m.ModelID)
		if availableOnly && !healthy {
			continue
		}
		items = append(items, rt.buildModelObject(snap, m))
	}
	if snap.exposeDebugHeaders() {
		w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   items,
	})
}

func (rt *meshRouter) handleModelByID(w http.ResponseWriter, r *http.Request) {
	snap := rt.snap.Load()
	if !rt.authorizeDataPlaneWithSnap(w, r, snap) {
		return
	}
	opState := rt.operationalStateWithSnap(snap)
	if opState == OpStateLoading || opState == OpStateDraining || opState == OpStateEmpty {
		rt.stats.rejected503.Add(1)
		w.Header().Set("Retry-After", "2")
		if snap.exposeDebugHeaders() {
			w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
		}
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "mesh_not_ready",
			"mesh router is not ready to serve requests")
		return
	}

	reqID := strings.TrimSpace(r.PathValue("id"))
	logicalID, ok := snap.aliasToModel[reqID]
	if !ok {
		writeJSONError(w, http.StatusNotFound, "invalid_request_error", "model_not_found",
			fmt.Sprintf("model %q is not configured in this mesh", reqID))
		return
	}

	m, exists := snap.modelsByID[logicalID]
	if !exists {
		m = planner.ModelConfig{ModelID: logicalID}
	}
	if snap.exposeDebugHeaders() {
		w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
	}
	writeJSONResponse(w, http.StatusOK, rt.buildModelObject(snap, m))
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
	return rt.operationalStateWithSnap(rt.snap.Load())
}

func (rt *meshRouter) operationalStateWithSnap(snap *routingSnapshot) OperationalState {
	if rt.draining.Load() {
		return OpStateDraining
	}
	if !rt.ready.Load() {
		return OpStateLoading
	}
	if snap == nil || len(snap.allSliceIDs) == 0 {
		return OpStateEmpty
	}

	now := rt.clock()
	telemetryEnabled := snap.cfg.Telemetry.Enabled == nil || *snap.cfg.Telemetry.Enabled

	eligible := 0
	degraded := false

	for _, sid := range snap.allSliceIDs {
		if rt.residency != nil {
			if rt.residency.IsSleeping(sid) {
				// Planned warm/cold standby slices are intentionally parked and do not degrade the mesh.
				continue
			}
			if !rt.residency.IsActive(sid) {
				degraded = true
				continue
			}
		}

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
			adapter := snap.sliceAdapters[sid]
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
	if rt.closed || rt.started {
		rt.lifeMu.Unlock()
		return
	}
	rt.started = true
	bgCtx, bgCancel := context.WithCancel(ctx)
	rt.bgCancel = bgCancel
	launchHealthBridge := rt.metrics != nil && rt.breakers != nil
	if launchHealthBridge {
		rt.bgWG.Add(1)
	}
	rt.lifeMu.Unlock()

	if rt.prefix != nil {
		rt.prefix.Start(bgCtx)
	}
	if launchHealthBridge {
		go rt.telemetryHealthBridgeLoop(bgCtx)
	}
}

func (rt *meshRouter) telemetryHealthBridgeLoop(ctx context.Context) {
	defer rt.bgWG.Done()

	interval := 250 * time.Millisecond
	if snap := rt.snap.Load(); snap != nil && snap.cfg.Telemetry.ScrapeIntervalMs > 0 {
		d := time.Duration(snap.cfg.Telemetry.ScrapeIntervalMs) * time.Millisecond
		if d < 50*time.Millisecond {
			d = 50 * time.Millisecond
		}
		if d > 1*time.Second {
			d = 1 * time.Second
		}
		interval = d
	}

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			rt.forwardTelemetryHealthToBreakers()
		}
	}
}

func (rt *meshRouter) forwardTelemetryHealthToBreakers() {
	if rt.metrics == nil || rt.breakers == nil {
		return
	}
	curSnap := rt.snap.Load()
	if curSnap == nil {
		return
	}
	telemetryEnabled := curSnap.cfg.Telemetry.Enabled == nil || *curSnap.cfg.Telemetry.Enabled
	if !telemetryEnabled {
		return
	}

	all := rt.metrics.SnapshotAll()
	for sid, mSnap := range all {
		if rt.residency != nil && rt.residency.IsSleeping(sid) {
			continue
		}
		adapter := curSnap.sliceAdapters[sid]
		if adapter == "" || adapter == planner.AdapterPassiveOnly {
			continue
		}
		if mSnap.ScrapeSeq == 0 {
			continue
		}
		rt.breakers.ObserveTelemetry(sid, breaker.TelemetrySample{
			ScrapeOK:       mSnap.ScrapeOK,
			KVUsage:        mSnap.KVUsage,
			ActiveInFlight: rt.metrics.LocalInFlight(sid),
			ScrapeSeq:      mSnap.ScrapeSeq,
			ObservedAt:     mSnap.ObservedAt,
		})
	}
}

func (rt *meshRouter) incPriorityShed429(lane planner.SLATier) {
	switch lane {
	case planner.SLARealtime:
		rt.stats.shed429Realtime.Add(1)
	case planner.SLABatch:
		rt.stats.shed429Batch.Add(1)
	default:
		rt.stats.shed429Standard.Add(1)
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
		Rejected429:         rt.stats.rejected429.Load(),
		Rejected413:         rt.stats.rejected413.Load(),
		ModelFallbacks:      rt.stats.modelFallbacks.Load(),
		PriorityShed429: map[string]int64{
			string(planner.SLARealtime): rt.stats.shed429Realtime.Load(),
			string(planner.SLAStandard): rt.stats.shed429Standard.Load(),
			string(planner.SLABatch):    rt.stats.shed429Batch.Load(),
		},
	}
}

func (rt *meshRouter) Close() error {
	var closeErr error
	rt.closeOnce.Do(func() {
		rt.lifeMu.Lock()
		rt.closed = true
		cancel := rt.bgCancel
		rt.lifeMu.Unlock()

		rt.draining.Store(true)
		if cancel != nil {
			cancel()
		}
		rt.bgWG.Wait()
		if rt.prefix != nil {
			closeErr = rt.prefix.Close()
		}
		if curSnap := rt.snap.Load(); curSnap != nil && curSnap.transport != nil {
			curSnap.transport.CloseIdleConnections()
		}
		rt.lifeMu.Lock()
		retired := slices.Clone(rt.retiredTransports)
		rt.retiredTransports = nil
		rt.lifeMu.Unlock()
		for _, tr := range retired {
			if tr != nil {
				tr.CloseIdleConnections()
			}
		}
	})
	return closeErr
}

func (snap *routingSnapshot) resolveModelCandidates(reqModel string) (string, []Candidate, bool) {
	logicalID, ok := snap.aliasToModel[reqModel]
	if !ok {
		return "", nil, false
	}
	cands, ok := snap.modelCandidates[logicalID]
	return logicalID, cands, ok
}

func (rt *meshRouter) modelAdmissionMutex(logicalModelID string) *sync.Mutex {
	rt.admissionMapMu.RLock()
	mu, ok := rt.admissionMu[logicalModelID]
	rt.admissionMapMu.RUnlock()
	if ok {
		return mu
	}

	rt.admissionMapMu.Lock()
	mu, ok = rt.admissionMu[logicalModelID]
	if !ok {
		mu = &sync.Mutex{}
		rt.admissionMu[logicalModelID] = mu
	}
	rt.admissionMapMu.Unlock()
	return mu
}

func (snap *routingSnapshot) resolveSLATier(logicalModelID, slaHeader string) planner.SLATier {
	tier := normalizeSLATier(slaHeader)
	if tier == "" {
		if m, ok := snap.modelsByID[logicalModelID]; ok {
			tier = m.DefaultSLATier
		}
	}
	if tier == "" {
		tier = planner.SLAStandard
	}
	return tier
}

func (snap *routingSnapshot) resolveWeightsForTier(tier planner.SLATier) planner.ScoreWeights {
	if tier != "" && snap.cfg.Routing.SLATierWeightOverrides != nil {
		if override, ok := snap.cfg.Routing.SLATierWeightOverrides[tier]; ok {
			return override
		}
	}
	return snap.cfg.Routing.Weights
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

func (snap *routingSnapshot) requestedVendorPin(r *http.Request) (planner.Vendor, bool) {
	headerName := snap.cfg.Routing.VendorPinHeader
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

func (snap *routingSnapshot) stickySessionHeader() string {
	if snap.cfg.Routing.StickySessionHeader != "" {
		return snap.cfg.Routing.StickySessionHeader
	}
	return HeaderSessionID
}

func (snap *routingSnapshot) canaryOverrideHeader() string {
	if snap.cfg.Canary.HeaderOverride != "" {
		return snap.cfg.Canary.HeaderOverride
	}
	return HeaderCanary
}

func (snap *routingSnapshot) maxBodyBytes() int64 {
	if snap.cfg.Routing.MaxRequestBodyBytes > 0 {
		return snap.cfg.Routing.MaxRequestBodyBytes
	}
	return planner.DefaultMaxBodyBytes
}

func (snap *routingSnapshot) maxPreFirstByteRetries() int {
	n := snap.cfg.Routing.EffectiveMaxPreFirstByteRetries()
	if n < 0 {
		return 0
	}
	return n
}

func (snap *routingSnapshot) epsilonTieBand() float64 {
	return snap.cfg.Routing.Normalization.EffectiveEpsilonTieBand()
}

func (snap *routingSnapshot) allowCrossVendorL7Fallback() bool {
	if snap.cfg.Routing.AllowCrossVendorL7Fallback == nil {
		return true
	}
	return *snap.cfg.Routing.AllowCrossVendorL7Fallback
}

func (snap *routingSnapshot) exposeDebugHeaders() bool {
	return snap != nil && snap.cfg != nil && snap.cfg.Network.ExposeDebugHeaders
}

func (snap *routingSnapshot) trustInternalRoutingHeaders() bool {
	return snap != nil && snap.cfg != nil && snap.cfg.Routing.TrustInternalRoutingHeaders
}

func (snap *routingSnapshot) ttftTimeout() time.Duration {
	if snap.cfg.CircuitBreaker.TTFTTimeoutMs > 0 {
		return time.Duration(snap.cfg.CircuitBreaker.TTFTTimeoutMs) * time.Millisecond
	}
	return time.Duration(defaultTTFTTimeoutMs) * time.Millisecond
}

func (snap *routingSnapshot) tbtTimeout() time.Duration {
	if snap.cfg.CircuitBreaker.MaxTBTStallMs > 0 {
		return time.Duration(snap.cfg.CircuitBreaker.MaxTBTStallMs) * time.Millisecond
	}
	return time.Duration(defaultTBTTimeoutMs) * time.Millisecond
}

func (snap *routingSnapshot) effectiveTTFTTimeout(cand Candidate) time.Duration {
	if cand.Slice.TTFTTimeoutMs > 0 {
		return time.Duration(cand.Slice.TTFTTimeoutMs) * time.Millisecond
	}
	if cand.Pool.TTFTTimeoutMs > 0 {
		return time.Duration(cand.Pool.TTFTTimeoutMs) * time.Millisecond
	}
	return snap.ttftTimeout()
}

func (snap *routingSnapshot) effectiveTBTTimeout(cand Candidate) time.Duration {
	if cand.Slice.MaxTBTStallMs > 0 {
		return time.Duration(cand.Slice.MaxTBTStallMs) * time.Millisecond
	}
	if cand.Pool.MaxTBTStallMs > 0 {
		return time.Duration(cand.Pool.MaxTBTStallMs) * time.Millisecond
	}
	return snap.tbtTimeout()
}

func (snap *routingSnapshot) downstreamWriteTimeout() time.Duration {
	if snap.cfg.Routing.DownstreamWriteTimeoutMs > 0 {
		return time.Duration(snap.cfg.Routing.DownstreamWriteTimeoutMs) * time.Millisecond
	}
	return time.Duration(defaultDownstreamWriteMs) * time.Millisecond
}

func (rt *meshRouter) bodyReadTimeout() time.Duration {
	if rt.bodyReadTimeoutOverride > 0 {
		return rt.bodyReadTimeoutOverride
	}
	return defaultBodyReadTimeout
}
