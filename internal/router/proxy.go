// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/textproto"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
)

// Fixed 32 KiB buffer pool with strict capacity guard on Get and Put (TRAP-02).
var proxyBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, DefaultProxyBufferSize)
		return &b
	},
}

func borrowProxyBuf() *[]byte {
	p, ok := proxyBufPool.Get().(*[]byte)
	if !ok || p == nil || cap(*p) != DefaultProxyBufferSize {
		b := make([]byte, DefaultProxyBufferSize)
		return &b
	}
	*p = (*p)[:DefaultProxyBufferSize]
	return p
}

func releaseProxyBuf(p *[]byte) {
	if p == nil || cap(*p) != DefaultProxyBufferSize {
		return
	}
	*p = (*p)[:DefaultProxyBufferSize]
	proxyBufPool.Put(p)
}

var hopByHopHeaders = map[string]bool{
	"Connection":          true,
	"Keep-Alive":          true,
	"Proxy-Authenticate":  true,
	"Proxy-Authorization": true,
	"Proxy-Connection":    true,
	"Te":                  true,
	"Trailer":             true,
	"Transfer-Encoding":   true,
	"Upgrade":             true,
}

var strippedClientAuthHeaders = map[string]bool{
	"Authorization":   true,
	"Cookie":          true,
	"X-Api-Key":       true,
	"X-Admin-Api-Key": true,
	"Accept-Encoding": true,
	"Host":            true,
	"Content-Length":  true,
}

const maxModelFallbackDepth = 3

var terminalStreamAbortEvent = []byte(
	"event: error\ndata: {\"error\":{\"type\":\"upstream_stream_interrupted\",\"code\":\"stream_aborted\"}}\n\n",
)

type inferenceMeta struct {
	Model               string          `json:"model"`
	Stream              bool            `json:"stream"`
	MaxTokens           int             `json:"max_tokens"`
	MaxCompletionTokens int             `json:"max_completion_tokens"`
	Messages            json.RawMessage `json:"messages"`
	System              json.RawMessage `json:"system"`
	Prompt              json.RawMessage `json:"prompt"`
	Input               json.RawMessage `json:"input"`
}

type preCommitResult struct {
	resp           *http.Response
	cancelUpstream context.CancelFunc
	isSSE          bool
	preCommitBuf   []byte
	alreadyEOF     bool
	seenSemantic   bool
	watchdog       *breaker.StreamBudgetWatchdog
	parser         *SSEParser
	classifier     *SSEEventClassifier
	ttftMs         float64
	lastTokenAt    time.Time
	tbtSumMs       float64
	tbtCount       int
}

type preCommitError struct {
	err            error
	outcome        breaker.OutcomeKind
	statusCode     int
	retryable      bool
	clientCanceled bool
}

func (rt *meshRouter) handleInference(endpointKind string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		rt.stats.totalRequests.Add(1)
		// Capture immutable routing snapshot once for the entire request / SSE stream lifecycle.
		snap := rt.snap.Load()

		// FOUNDER LOCK #2a: Enforce optional constant-time data-plane auth (Bearer + Anthropic x-api-key).
		if !rt.authorizeDataPlaneWithSnap(w, r, snap) {
			return
		}

		// Enforce 4-state operational readiness gate (LOADING / DRAINING / EMPTY -> 503).
		opState := rt.operationalStateWithSnap(snap)
		if opState == OpStateLoading || opState == OpStateDraining || opState == OpStateEmpty {
			rt.stats.rejected503.Add(1)
			w.Header().Set("Retry-After", "2")
			if snap.exposeDebugHeaders() {
				w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
			}
			writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "mesh_not_ready",
				fmt.Sprintf("mesh router is in %s state", opState))
			return
		}

		// FOUNDER LOCK #2a: Bound request body with http.MaxBytesReader and read deadline against slow-body DoS.
		maxBody := snap.maxBodyBytes()
		r.Body = http.MaxBytesReader(w, r.Body, maxBody)
		bodyRC := http.NewResponseController(w)
		if readBudget := rt.bodyReadTimeout(); readBudget > 0 {
			_ = bodyRC.SetReadDeadline(time.Now().Add(readBudget))
		}
		reqBody, err := io.ReadAll(r.Body)
		// Always clear read deadline immediately after body read before upstream I/O or SSE streaming.
		_ = bodyRC.SetReadDeadline(time.Time{})
		if err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				rt.stats.rejected413.Add(1)
				writeJSONError(w, http.StatusRequestEntityTooLarge, "invalid_request_error",
					"request_body_too_large", "request body exceeds maximum allowed size")
				return
			}
			var netErr net.Error
			if errors.Is(err, os.ErrDeadlineExceeded) || (errors.As(err, &netErr) && netErr.Timeout()) {
				writeJSONError(w, http.StatusRequestTimeout, "invalid_request_error",
					"request_body_timeout", "timed out reading request body")
				return
			}
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
				"invalid_request_body", "failed to read request body")
			return
		}

		var meta inferenceMeta
		if err := json.Unmarshal(reqBody, &meta); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
				"invalid_json", "request body must be valid JSON")
			return
		}
		reqModel := strings.TrimSpace(meta.Model)
		if reqModel == "" {
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
				"missing_model", "request JSON must specify a non-empty model")
			return
		}

		logicalModelID, allCands, ok := snap.resolveModelCandidates(reqModel)
		if !ok || len(allCands) == 0 {
			writeJSONError(w, http.StatusNotFound, "invalid_request_error",
				"model_not_found", fmt.Sprintf("model %q is not configured in this mesh", reqModel))
			return
		}

		// Enforce ModelConfig.APIProtocols when explicitly configured.
		reqProto := endpointKindToProtocol(endpointKind)
		if reqProto != "" {
			if modCfg, hasModel := snap.modelsByID[logicalModelID]; hasModel && len(modCfg.APIProtocols) > 0 {
				if !slices.Contains(modCfg.APIProtocols, reqProto) {
					writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
						"unsupported_api_protocol",
						fmt.Sprintf("model %q does not support protocol %q (supported: %v)", logicalModelID, reqProto, modCfg.APIProtocols))
					return
				}
			}
		}

		trustHeaders := snap.trustInternalRoutingHeaders()

		var (
			pinnedVendor   planner.Vendor
			hasVendorPin   bool
			servingRoleHdr string
			sessionKey     string
			canaryOverride string
			isShadowLoop   bool
			slaHeader      string
			tenantNS       string
			strictModel    bool
		)
		if trustHeaders {
			pinnedVendor, hasVendorPin = snap.requestedVendorPin(r)
			servingRoleHdr = r.Header.Get(HeaderServingRole)
			sessionKey = strings.TrimSpace(r.Header.Get(snap.stickySessionHeader()))
			canaryOverride = strings.TrimSpace(r.Header.Get(snap.canaryOverrideHeader()))
			isShadowLoop = strings.TrimSpace(r.Header.Get(HeaderShadow)) != ""
			slaHeader = strings.TrimSpace(r.Header.Get(HeaderSLATier))
			if slaHeader == "" {
				slaHeader = strings.TrimSpace(r.Header.Get(HeaderSLATierAlias))
			}
			tenantNS = strings.TrimSpace(r.Header.Get(HeaderTenantNamespace))
			strictModel = parseBoolHeader(r.Header.Get(HeaderStrictModel))
		}

		estTokens := estimateRequestTokens(meta)
		estPrefillToks := int64(estTokens)
		allowFallback := snap.cfg.Routing.AllowModelFallback && !strictModel

		type modelHop struct {
			modelID string
			depth   int
		}
		queue := []modelHop{{modelID: logicalModelID, depth: 0}}
		visitedModels := map[string]bool{logicalModelID: true}

		var (
			lastErr             *preCommitError
			sawAllSaturated     bool
			lastEffectiveLane   = snap.resolveSLATier(logicalModelID, slaHeader)
			primaryVendorPinned bool
		)

		enqueueFallbacks := func(curModelID string, curDepth int) {
			if !allowFallback || curDepth >= maxModelFallbackDepth {
				return
			}
			modCfg, hasMod := snap.modelsByID[curModelID]
			if !hasMod {
				return
			}
			for _, rawFB := range modCfg.FallbackModels {
				fbID := strings.TrimSpace(rawFB)
				if fbID == "" {
					continue
				}
				if canonical, exists := snap.aliasToModel[fbID]; exists {
					fbID = canonical
				}
				if visitedModels[fbID] {
					continue
				}
				if len(snap.modelCandidates[fbID]) == 0 {
					continue
				}
				visitedModels[fbID] = true
				queue = append(queue, modelHop{modelID: fbID, depth: curDepth + 1})
			}
		}

		for qIdx := 0; qIdx < len(queue); qIdx++ {
			hop := queue[qIdx]
			curModelID := hop.modelID
			isFallback := curModelID != logicalModelID

			if r.Context().Err() != nil {
				rt.stats.clientCancellations.Add(1)
				return
			}

			curAllCands := snap.modelCandidates[curModelID]
			if len(curAllCands) == 0 {
				enqueueFallbacks(curModelID, hop.depth)
				continue
			}

			// Fallback targets must also support the requested API protocol.
			if isFallback && reqProto != "" {
				if modCfg, hasModel := snap.modelsByID[curModelID]; hasModel && len(modCfg.APIProtocols) > 0 {
					if !slices.Contains(modCfg.APIProtocols, reqProto) {
						enqueueFallbacks(curModelID, hop.depth)
						continue
					}
				}
			}

			candidates := curAllCands
			if hasVendorPin {
				filtered := make([]Candidate, 0, len(curAllCands))
				for _, c := range curAllCands {
					if c.Pool.Vendor == pinnedVendor {
						filtered = append(filtered, c)
					}
				}
				if len(filtered) == 0 {
					if !isFallback {
						primaryVendorPinned = true
					}
					if !allowFallback {
						break
					}
					enqueueFallbacks(curModelID, hop.depth)
					continue
				}
				candidates = filtered
			}

			// Apply ServingRole and MaxContextTokens candidate preference filters cleanly.
			candidates = filterCandidatesByServingRole(candidates, endpointKind, servingRoleHdr)
			candidates = filterCandidatesByMaxContext(candidates, estTokens)

			// Apply tiered live recovery selection (primary -> standby_dr -> edge_autonomous) with anti-flap hold.
			tierCandidates := candidates
			activeRecoveryTier := planner.RecoveryRolePrimary
			if rt.recovery != nil {
				tierHealth := rt.computeRecoveryTierHealth(candidates)
				activeRecoveryTier, _ = rt.recovery.SelectActiveTier(curModelID, tierHealth)
				if tierFiltered := filterCandidatesByRecoveryRole(candidates, activeRecoveryTier); len(tierFiltered) > 0 {
					tierCandidates = tierFiltered
				}
			}

			// Evaluate canary routing and asynchronous shadow mirroring decision.
			var canaryDec canary.Decision
			if rt.canaries != nil {
				canaryDec = rt.canaries.Decide(curModelID, sessionKey, canaryOverride)
			}

			primaryCandidates := tierCandidates
			var baselineFallback []Candidate
			if canaryDec.TargetPoolID != "" {
				poolFiltered := filterCandidatesByPool(tierCandidates, canaryDec.TargetPoolID)
				if len(poolFiltered) > 0 {
					primaryCandidates = poolFiltered
				} else if canaryDec.RolledBack && activeRecoveryTier == planner.RecoveryRolePrimary {
					if !allowFallback {
						rt.stats.rejected503.Add(1)
						w.Header().Set("Retry-After", "2")
						writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
							"no_healthy_backends", "no baseline slices match routing constraints")
						return
					}
					enqueueFallbacks(curModelID, hop.depth)
					continue
				} else {
					// Client pinned vendor or failed over outside canaryDec.TargetPoolID: clear canary attribution
					// so unrelated pool outcomes never pollute canary rollback statistics.
					canaryDec.Role = canary.RoleNone
					canaryDec.ExperimentID = ""
					canaryDec.ShouldShadow = false
					canaryDec.ShadowPoolID = ""
				}

				// Allow baseline fallback when canary pool has zero healthy slices, unless explicitly forced.
				overrideLower := strings.ToLower(canaryOverride)
				isForcedCanary := overrideLower == "force" || overrideLower == "canary"
				if canaryDec.Role == canary.RoleCanary && !canaryDec.RolledBack && !isForcedCanary {
					if expStatus, hasExp := rt.canaries.Status(canaryDec.ExperimentID); hasExp && expStatus.BaselinePoolID != "" {
						baselineFallback = filterCandidatesByPool(tierCandidates, expStatus.BaselinePoolID)
					}
				}
			}

			// TRAP-06: Skip shadow dispatch whenever a trusted internal request carries X-MagicBox-Shadow.
			if canaryDec.ShouldShadow && canaryDec.ShadowPoolID != "" && rt.canaries != nil && !isShadowLoop {
				rt.maybeDispatchShadow(snap, r, reqBody, canaryDec)
			}

			// Extract tenant-namespaced prefix keys and look up warm affinity ONCE outside the admission lock.
			effectiveLane := snap.resolveSLATier(curModelID, slaHeader)
			lastEffectiveLane = effectiveLane
			weights := snap.resolveWeightsForTier(effectiveLane)
			laneRatios := resolvePriorityLaneRatios(snap.cfg.Routing.PriorityLanes, effectiveLane)

			var prefixKeys []BlockHash
			var prefixScores map[string]float64
			if rt.prefix != nil {
				prefixKeys = rt.prefix.ExtractKeysWithNamespace(tenantNS, endpointKind, curModelID, reqBody)
				candSliceIDs := make([]string, 0, len(candidates))
				for _, c := range candidates {
					candSliceIDs = append(candSliceIDs, c.Slice.SliceID)
				}
				prefixScores = rt.prefix.Lookup(prefixKeys, candSliceIDs)
			}

			// Phase 1: Pre-Commit loop (STRUCTURAL BARRIER: w is NEVER passed to attemptPreCommit).
			maxAttempts := 1 + snap.maxPreFirstByteRetries()
			tried := make(map[string]bool, maxAttempts)
			activePool := primaryCandidates
			activeCanaryRole := canaryDec.Role
			switchedToBaseline := false
			allowCrossVendor := snap.allowCrossVendorL7Fallback()
			var lockedPrimaryVendor planner.Vendor

			modelSawSaturated := false
			var modelLastErr *preCommitError

			for attempt := 0; attempt < maxAttempts; attempt++ {
				if r.Context().Err() != nil {
					rt.stats.clientCancellations.Add(1)
					return
				}

				// Re-evaluate live recovery tier on retry so a mid-request primary breaker trip
				// promotes cleanly to standby_dr or edge_autonomous within the same request.
				if attempt > 0 && rt.recovery != nil {
					tierHealth := rt.computeRecoveryTierHealth(candidates)
					nextTier, _ := rt.recovery.SelectActiveTier(curModelID, tierHealth)
					if nextTier != activeRecoveryTier {
						activeRecoveryTier = nextTier
						if nextFiltered := filterCandidatesByRecoveryRole(candidates, nextTier); len(nextFiltered) > 0 {
							activePool = nextFiltered
							activeCanaryRole = canary.RoleNone
							canaryDec.ExperimentID = ""
							switchedToBaseline = true
							lockedPrimaryVendor = ""
						}
					}
				}

				poolForAttempt := activePool
				if !allowCrossVendor && lockedPrimaryVendor != "" {
					poolForAttempt = filterCandidatesByVendor(poolForAttempt, lockedPrimaryVendor)
				}

				chosen, releaseAttempt, releasePrefill, acqOutcome := rt.selectAndAcquire(
					snap,
					curModelID,
					poolForAttempt,
					prefixScores,
					weights,
					tried,
					estPrefillToks,
					laneRatios,
				)
				if acqOutcome == acquireAllSaturated {
					modelSawSaturated = true
				}
				if acqOutcome != acquireOK && !switchedToBaseline && len(baselineFallback) > 0 {
					fbPool := baselineFallback
					if !allowCrossVendor && lockedPrimaryVendor != "" {
						fbPool = filterCandidatesByVendor(fbPool, lockedPrimaryVendor)
					}
					if len(fbPool) > 0 {
						switchedToBaseline = true
						activePool = fbPool
						activeCanaryRole = canary.RoleBaseline
						chosen, releaseAttempt, releasePrefill, acqOutcome = rt.selectAndAcquire(
							snap,
							curModelID,
							activePool,
							prefixScores,
							weights,
							tried,
							estPrefillToks,
							laneRatios,
						)
						if acqOutcome == acquireAllSaturated {
							modelSawSaturated = true
						}
					}
				}
				if acqOutcome != acquireOK {
					break
				}
				if lockedPrimaryVendor == "" {
					lockedPrimaryVendor = chosen.Candidate.Pool.Vendor
				}

				if attempt > 0 {
					rt.stats.preFirstByteRetries.Add(1)
				}

				res, attemptErr := rt.attemptPreCommit(snap, r, chosen.Candidate, reqBody, reqModel, meta.Stream)
				if attemptErr == nil {
					// Phase 2: Commit Barrier: hand off to commitAndStream with NO retry loop or candidates.
					fallbackHeaderVal := ""
					if isFallback {
						rt.stats.modelFallbacks.Add(1)
						fallbackHeaderVal = curModelID
					}
					effectiveDec := canaryDec
					effectiveDec.Role = activeCanaryRole
					rt.commitAndStream(snap, w, r, res, chosen.Candidate, effectiveDec, prefixKeys, releaseAttempt, releasePrefill, fallbackHeaderVal)
					return
				}

				// Pre-commit attempt failed: release admission slot + prefill tokens and record fault immediately.
				releaseAttempt()
				modelLastErr = attemptErr
				lastErr = attemptErr

				if attemptErr.clientCanceled || r.Context().Err() != nil {
					rt.stats.clientCancellations.Add(1)
					rt.recordOutcome(chosen.Candidate.Slice.SliceID, canaryDec.ExperimentID, activeCanaryRole,
						breaker.RequestOutcome{
							Kind:       breaker.OutcomeClientCanceled,
							ObservedAt: rt.clock(),
						}, 0, 0)
					return
				}

				if attemptErr.outcome != "" {
					rt.recordOutcome(chosen.Candidate.Slice.SliceID, canaryDec.ExperimentID, activeCanaryRole,
						breaker.RequestOutcome{
							Kind:       attemptErr.outcome,
							StatusCode: attemptErr.statusCode,
							ObservedAt: rt.clock(),
						}, 0, 0)
				}

				if !attemptErr.retryable {
					break
				}
			}

			if modelLastErr == nil && modelSawSaturated {
				sawAllSaturated = true
				// Saturation (429) on live healthy slices must shed cleanly, not silently mask into fallback_models.
				break
			}
			if modelLastErr != nil && (!modelLastErr.retryable ||
				(modelLastErr.statusCode >= http.StatusBadRequest && modelLastErr.statusCode < http.StatusInternalServerError)) {
				// Never trigger model fallback on non-retryable errors or upstream 4xx responses.
				break
			}

			enqueueFallbacks(curModelID, hop.depth)
		}

		// Preserve explicit pinned-vendor 503 error code when primary vendor pin matched zero slices.
		if primaryVendorPinned && !sawAllSaturated && lastErr == nil {
			rt.stats.rejected503.Add(1)
			w.Header().Set("Retry-After", "2")
			if snap.exposeDebugHeaders() {
				w.Header().Set(HeaderMeshState, strings.ToLower(string(opState)))
			}
			writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
				"no_candidates_for_pinned_vendor",
				fmt.Sprintf("no slices available for model %q on pinned vendor %q", logicalModelID, pinnedVendor))
			return
		}

		// Distinguish all live slices hard-capped (HTTP 429) from breaker OPEN / no healthy backends (HTTP 503).
		if lastErr == nil && sawAllSaturated {
			rt.stats.rejected429.Add(1)
			rt.incPriorityShed429(lastEffectiveLane)
			w.Header().Set("Retry-After", "1")
			if snap.exposeDebugHeaders() {
				w.Header().Set(HeaderMeshState, strings.ToLower(string(rt.operationalStateWithSnap(snap))))
			}
			writeJSONError(w, http.StatusTooManyRequests, "rate_limit_error", "slice_overloaded",
				"all eligible upstream slices are saturated at KV, queue, or prefill token hard cap")
			return
		}

		// All pre-commit attempts exhausted without writing a single byte to w.
		rt.stats.rejected503.Add(1)
		w.Header().Set("Retry-After", "2")
		if snap.exposeDebugHeaders() {
			w.Header().Set(HeaderMeshState, strings.ToLower(string(rt.operationalStateWithSnap(snap))))
		}
		errMsg := "no healthy upstream slices available to serve request"
		if lastErr != nil && lastErr.err != nil {
			errMsg = fmt.Sprintf("upstream unavailable after pre-commit attempts: %v", lastErr.err)
		}
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "upstream_unavailable", errMsg)
	}
}

type acquireOutcome uint8

const (
	acquireNoHealthy acquireOutcome = iota
	acquireAllSaturated
	acquireOK
)

// selectAndAcquire atomically runs ScoreCandidates -> epsilon-tie P2C -> breaker.Allow ->
// prefill token reservation -> IncInFlight inside a sub-microsecond per-model mutex that is
// NEVER held across network I/O (TRAP-04).
func (rt *meshRouter) selectAndAcquire(
	snap *routingSnapshot,
	logicalModelID string,
	pool []Candidate,
	prefixScores map[string]float64,
	weights planner.ScoreWeights,
	tried map[string]bool,
	estPrefillToks int64,
	laneRatios effectiveLaneRatios,
) (ScoredCandidate, func(), func(), acquireOutcome) {
	mu := rt.modelAdmissionMutex(logicalModelID)
	mu.Lock()
	defer mu.Unlock()

	remaining := make([]Candidate, 0, len(pool))
	for _, c := range pool {
		if !tried[c.Slice.SliceID] {
			remaining = append(remaining, c)
		}
	}
	if len(remaining) == 0 {
		return ScoredCandidate{}, nil, nil, acquireNoHealthy
	}

	now := rt.clock()
	norm := snap.cfg.Routing.Normalization
	eval := scoreCandidatesWithOptions(remaining, prefixScores, rt.metrics, weights, norm, now, scoreOptions{
		breakers:       rt.breakers,
		residency:      rt.residency,
		estPrefillToks: estPrefillToks,
		laneRatios:     laneRatios,
	})
	algorithm := snap.cfg.Routing.Algorithm
	eps := snap.epsilonTieBand()
	sawPrefillHardCap := false

	tryList := func(list []ScoredCandidate, enforcePrefillHardCap bool) (ScoredCandidate, func(), func(), bool) {
		if len(list) == 0 {
			return ScoredCandidate{}, nil, nil, false
		}
		sortByAlgorithm(list, algorithm)
		for len(list) > 0 {
			idx := selectFromScored(list, algorithm, eps, rt.randIntN)
			chosen := list[idx]
			sliceID := chosen.Candidate.Slice.SliceID

			allowed := true
			releaseBreaker := func() {}
			if rt.breakers != nil {
				allowed, releaseBreaker = rt.breakers.Allow(sliceID)
			}

			tried[sliceID] = true
			if !allowed {
				list = append(list[:idx], list[idx+1:]...)
				continue
			}

			// Atomically reserve prefill tokens and re-verify hard cap so concurrent requests
			// cannot race past max_prefill_tokens_in_flight.
			_, effPfHard := effectiveSlicePrefillCaps(chosen.Candidate.Slice, norm, laneRatios)
			reservedPrefill := int64(0)
			if rt.metrics != nil && estPrefillToks > 0 {
				after := rt.metrics.AddPrefillTokensInFlight(sliceID, estPrefillToks)
				if enforcePrefillHardCap && effPfHard > 0 && after > int64(effPfHard) {
					rt.metrics.AddPrefillTokensInFlight(sliceID, -estPrefillToks)
					releaseBreaker()
					sawPrefillHardCap = true
					list = append(list[:idx], list[idx+1:]...)
					continue
				}
				reservedPrefill = estPrefillToks
			}

			if rt.metrics != nil {
				rt.metrics.IncInFlight(sliceID)
			}

			// Dekker barrier check: verify slice did not transition out of ACTIVE while acquiring.
			if rt.residency != nil && !rt.residency.IsActive(sliceID) {
				if rt.metrics != nil {
					rt.metrics.DecInFlight(sliceID)
					if reservedPrefill > 0 {
						rt.metrics.AddPrefillTokensInFlight(sliceID, -reservedPrefill)
					}
				}
				releaseBreaker()
				list = append(list[:idx], list[idx+1:]...)
				continue
			}

			var prefillOnce sync.Once
			releasePrefill := func() {
				prefillOnce.Do(func() {
					if rt.metrics != nil && reservedPrefill > 0 {
						rt.metrics.AddPrefillTokensInFlight(sliceID, -reservedPrefill)
					}
				})
			}

			var once sync.Once
			release := func() {
				once.Do(func() {
					releasePrefill()
					releaseBreaker()
					if rt.metrics != nil {
						rt.metrics.DecInFlight(sliceID)
					}
				})
			}
			return chosen, release, releasePrefill, true
		}
		return ScoredCandidate{}, nil, nil, false
	}

	if chosen, release, releasePrefill, ok := tryList(eval.scored, true); ok {
		return chosen, release, releasePrefill, acquireOK
	}

	if sawPrefillHardCap {
		return ScoredCandidate{}, nil, nil, acquireAllSaturated
	}

	if len(eval.saturated) > 0 {
		// Check whether any hard-capped slice is live (breaker CLOSED / no breaker) so we
		// distinguish true saturation (HTTP 429) from all-OPEN breakers (HTTP 503).
		hasLiveSaturated := false
		for _, sc := range eval.saturated {
			if rt.breakers == nil {
				hasLiveSaturated = true
				break
			}
			if st, ok := rt.breakers.Status(sc.Candidate.Slice.SliceID); !ok || st.State == breaker.StateClosed {
				hasLiveSaturated = true
				break
			}
		}
		if hasLiveSaturated {
			if eval.mustFailFast429 {
				return ScoredCandidate{}, nil, nil, acquireAllSaturated
			}
			// Graceful fallback when non-saturated slices were breaker-OPEN but a saturated slice is live.
			fallback := make([]ScoredCandidate, 0, len(eval.saturated))
			for _, sc := range eval.saturated {
				if !tried[sc.Candidate.Slice.SliceID] {
					fallback = append(fallback, sc)
				}
			}
			if chosen, release, releasePrefill, ok := tryList(fallback, false); ok {
				return chosen, release, releasePrefill, acquireOK
			}
		}
	}

	return ScoredCandidate{}, nil, nil, acquireNoHealthy
}

// attemptPreCommit performs Phase 1 against ONE candidate slice.
// By design it does NOT accept http.ResponseWriter, making pre-commit response writes
// or comment leakage structurally impossible (TRAP-01).
func (rt *meshRouter) attemptPreCommit(
	snap *routingSnapshot,
	r *http.Request,
	cand Candidate,
	reqBody []byte,
	reqModel string,
	isStreamReq bool,
) (*preCommitResult, *preCommitError) {
	// TRAP-13: Per-attempt immutable top-level JSON "model" rewrite without mutating reqBody.
	targetUpstreamModel := cand.Pool.UpstreamModelID
	if targetUpstreamModel == "" {
		targetUpstreamModel = cand.Pool.ModelID
	}
	attemptBody := reqBody
	if targetUpstreamModel != "" && targetUpstreamModel != reqModel {
		rewritten, err := rewriteTopLevelModel(reqBody, targetUpstreamModel)
		if err != nil {
			return nil, &preCommitError{
				err:       err,
				retryable: false,
			}
		}
		attemptBody = rewritten
	}

	targetURL := buildUpstreamURL(cand.Slice.Endpoint, r.URL.Path, r.URL.RawQuery)
	upstreamCtx, cancelUpstream := context.WithCancel(r.Context())

	//nolint:gosec // G704: targetURL is constructed strictly from planner-validated slice endpoints with redirects disabled.
	upReq, err := http.NewRequestWithContext(upstreamCtx, r.Method, targetURL, bytes.NewReader(attemptBody))
	if err != nil {
		cancelUpstream()
		return nil, &preCommitError{
			err:       err,
			outcome:   breaker.OutcomeTransportError,
			retryable: true,
		}
	}
	upReq.ContentLength = int64(len(attemptBody))
	rt.populateUpstreamHeaders(snap, upReq.Header, r.Header, r.URL.Path, cand.Slice.APIKeyEnv)

	ttftTimeout := snap.effectiveTTFTTimeout(cand)
	tbtTimeout := snap.effectiveTBTTimeout(cand)

	startTime := rt.clock()
	// Enforce each slice's own TTFT budget while waiting for response headers so raising the
	// shared Transport ResponseHeaderTimeout for a serverless cold-start slice never delays
	// zombie detection on faster slices.
	var headerTimedOut atomic.Bool
	var headerTimer *time.Timer
	if ttftTimeout > 0 {
		headerTimer = time.AfterFunc(ttftTimeout, func() {
			headerTimedOut.Store(true)
			cancelUpstream()
		})
	}
	// #nosec G704 -- upstream slice endpoints are validated by planner.Validate and redirects are disabled
	resp, err := snap.httpClient.Do(upReq)
	if headerTimer != nil {
		headerTimer.Stop()
	}
	if err != nil {
		cancelUpstream()
		if r.Context().Err() != nil {
			return nil, &preCommitError{
				err:            r.Context().Err(),
				outcome:        breaker.OutcomeClientCanceled,
				clientCanceled: true,
			}
		}
		if headerTimedOut.Load() {
			return nil, &preCommitError{
				err:       breaker.ErrTTFTTimeout,
				outcome:   breaker.OutcomeTTFTZombie,
				retryable: true,
			}
		}
		return nil, &preCommitError{
			err:       err,
			outcome:   breaker.OutcomeTransportError,
			retryable: true,
		}
	}

	transferred := false
	defer func() {
		if !transferred {
			_ = resp.Body.Close()
			cancelUpstream()
		}
	}()

	// TRAP-08: Reject upstream 3xx redirects without following or forwarding Location headers.
	if resp.StatusCode >= http.StatusMultipleChoices && resp.StatusCode < http.StatusBadRequest {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, int64(maxErrorDrainBytes)))
		return nil, &preCommitError{
			err:        fmt.Errorf("upstream redirect blocked: HTTP %d", resp.StatusCode),
			outcome:    breaker.OutcomeTransportError,
			statusCode: resp.StatusCode,
			retryable:  true,
		}
	}

	// Pre-commit retryable upstream status codes: 429 / 500 / 502 / 503 / 504.
	if isRetryableStatus(resp.StatusCode) {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, int64(maxErrorDrainBytes)))
		var kind breaker.OutcomeKind
		if resp.StatusCode >= http.StatusInternalServerError {
			kind = breaker.OutcomeHTTP5xx
		}
		return nil, &preCommitError{
			err:        fmt.Errorf("upstream returned retryable HTTP %d", resp.StatusCode),
			outcome:    kind,
			statusCode: resp.StatusCode,
			retryable:  true,
		}
	}

	remainingTTFT := ttftTimeout
	if headerElapsed := rt.clock().Sub(startTime); headerElapsed > 0 {
		remainingTTFT = ttftTimeout - headerElapsed
		if remainingTTFT < time.Millisecond {
			remainingTTFT = time.Millisecond
		}
	}

	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	isSSE := strings.Contains(contentType, "text/event-stream")
	if !isSSE && isStreamReq && resp.StatusCode == http.StatusOK && contentType == "" {
		isSSE = true
	}

	bufPtr := borrowProxyBuf()
	defer releaseProxyBuf(bufPtr)
	buf := *bufPtr

	// Non-streaming path: wait under remaining TTFT budget for first response chunk before committing.
	if !isSSE {
		var timedOut atomic.Bool
		timer := time.AfterFunc(remainingTTFT, func() {
			timedOut.Store(true)
			cancelUpstream()
		})
		n, readErr := resp.Body.Read(buf)
		timer.Stop()

		if r.Context().Err() != nil {
			return nil, &preCommitError{
				err:            r.Context().Err(),
				outcome:        breaker.OutcomeClientCanceled,
				clientCanceled: true,
			}
		}

		if timedOut.Load() && n == 0 {
			return nil, &preCommitError{
				err:       breaker.ErrTTFTTimeout,
				outcome:   breaker.OutcomeTTFTZombie,
				retryable: true,
			}
		}

		if readErr != nil && !errors.Is(readErr, io.EOF) && n == 0 {
			return nil, &preCommitError{
				err:       readErr,
				outcome:   breaker.OutcomeTransportError,
				retryable: true,
			}
		}

		if resp.StatusCode == http.StatusOK && resp.ContentLength != 0 && n == 0 && errors.Is(readErr, io.EOF) {
			return nil, &preCommitError{
				err:       io.ErrUnexpectedEOF,
				outcome:   breaker.OutcomeTransportError,
				retryable: true,
			}
		}

		ttftMs := float64(rt.clock().Sub(startTime).Microseconds()) / 1000.0
		if ttftMs < 0 {
			ttftMs = 0
		}

		res := &preCommitResult{
			resp:           resp,
			cancelUpstream: cancelUpstream,
			isSSE:          false,
			preCommitBuf:   bytes.Clone(buf[:n]),
			alreadyEOF:     errors.Is(readErr, io.EOF),
			ttftMs:         ttftMs,
		}
		transferred = true
		return res, nil
	}

	// SSE streaming path: wait under remaining TTFT budget for the first semantic or terminal SSE event.
	watchdog := breaker.NewStreamBudgetWatchdog(remainingTTFT, tbtTimeout)
	parser := NewSSEParser(MaxSSELineBytes)
	classifier := NewSSEEventClassifier(MaxSSELineBytes)

	preCommitBuf := make([]byte, 0, 4096)
	committed := false
	seenSemantic := false
	lastSkippedComment := false
	lastLineBuffered := false
	var ttftMs float64
	var lastTokenAt time.Time
	var tbtSumMs float64
	var tbtCount int

	handleLine := func(line, rawEOL []byte) error {
		kind := classifier.ClassifyLine(line)
		watchdog.OnFrame(kind)

		if !committed {
			if isSSECommentLine(line) {
				lastSkippedComment = true
				lastLineBuffered = false
				return nil
			}
			if len(line) == 0 && lastSkippedComment {
				lastSkippedComment = false
				lastLineBuffered = false
				return nil
			}
			if len(line) == 0 && len(preCommitBuf) == 0 {
				lastLineBuffered = false
				return nil
			}
			lastSkippedComment = false
		}

		if len(preCommitBuf)+len(line)+len(rawEOL) > maxPreCommitBufferBytes {
			return ErrPreCommitBuffer
		}
		preCommitBuf = append(preCommitBuf, line...)
		preCommitBuf = append(preCommitBuf, rawEOL...)
		lastLineBuffered = true

		if kind == breaker.SSEFrameSemanticToken || kind == breaker.SSEFrameTerminal {
			now := rt.clock()
			if !committed {
				committed = true
				ttftMs = float64(now.Sub(startTime).Microseconds()) / 1000.0
				if ttftMs < 0 {
					ttftMs = 0
				}
				lastTokenAt = now
				if kind == breaker.SSEFrameSemanticToken || isJSONSSELine(line) {
					seenSemantic = true
				}
			} else if kind == breaker.SSEFrameSemanticToken {
				if !lastTokenAt.IsZero() {
					deltaMs := float64(now.Sub(lastTokenAt).Microseconds()) / 1000.0
					if deltaMs > 0 {
						tbtSumMs += deltaMs
						tbtCount++
					}
				}
				lastTokenAt = now
			}
		}

		return nil
	}

	handleSplitLF := func() error {
		if !lastLineBuffered && !committed {
			return nil
		}
		if len(preCommitBuf)+1 > maxPreCommitBufferBytes {
			return ErrPreCommitBuffer
		}
		preCommitBuf = append(preCommitBuf, '\n')
		return nil
	}

	for {
		if r.Context().Err() != nil {
			return nil, &preCommitError{
				err:            r.Context().Err(),
				outcome:        breaker.OutcomeClientCanceled,
				clientCanceled: true,
			}
		}

		rem := watchdog.BeforeRead()
		if rem <= 0 && !watchdog.Disarmed() {
			return nil, &preCommitError{
				err:       breaker.ErrTTFTTimeout,
				outcome:   breaker.OutcomeTTFTZombie,
				retryable: true,
			}
		}

		var timedOut atomic.Bool
		timer := time.AfterFunc(rem, func() {
			timedOut.Store(true)
			cancelUpstream()
		})
		t0 := rt.clock()
		n, readErr := resp.Body.Read(buf)
		elapsed := rt.clock().Sub(t0)
		timer.Stop()

		if timedOut.Load() && r.Context().Err() == nil && elapsed < rem {
			elapsed = rem
		}
		watchdog.AfterRead(elapsed)

		if r.Context().Err() != nil {
			return nil, &preCommitError{
				err:            r.Context().Err(),
				outcome:        breaker.OutcomeClientCanceled,
				clientCanceled: true,
			}
		}

		if n > 0 {
			if feedErr := parser.Feed(buf[:n], handleLine, handleSplitLF); feedErr != nil {
				return nil, &preCommitError{
					err:       feedErr,
					outcome:   breaker.OutcomeTransportError,
					retryable: true,
				}
			}
		}

		if errors.Is(readErr, io.EOF) {
			if eofErr := parser.FlushEOF(handleLine); eofErr != nil {
				return nil, &preCommitError{
					err:       eofErr,
					outcome:   breaker.OutcomeTransportError,
					retryable: true,
				}
			}
			if tailKind := classifier.FlushEvent(); tailKind != breaker.SSEFrameIgnore {
				watchdog.OnFrame(tailKind)
				if !committed && (tailKind == breaker.SSEFrameSemanticToken || tailKind == breaker.SSEFrameTerminal) {
					committed = true
					seenSemantic = tailKind == breaker.SSEFrameSemanticToken
				}
			}
		}

		if committed {
			// Preserve any partial line tail at the end of this chunk for exact downstream framing.
			if pending := parser.PendingBytes(); len(pending) > 0 {
				preCommitBuf = append(preCommitBuf, pending...)
			}
			res := &preCommitResult{
				resp:           resp,
				cancelUpstream: cancelUpstream,
				isSSE:          true,
				preCommitBuf:   preCommitBuf,
				alreadyEOF:     errors.Is(readErr, io.EOF),
				seenSemantic:   seenSemantic,
				watchdog:       watchdog,
				parser:         parser,
				classifier:     classifier,
				ttftMs:         ttftMs,
				lastTokenAt:    lastTokenAt,
				tbtSumMs:       tbtSumMs,
				tbtCount:       tbtCount,
			}
			transferred = true
			return res, nil
		}

		if watchdog.TimedOut() {
			return nil, &preCommitError{
				err:       breaker.ErrTTFTTimeout,
				outcome:   breaker.OutcomeTTFTZombie,
				retryable: true,
			}
		}

		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return nil, &preCommitError{
					err:       io.ErrUnexpectedEOF,
					outcome:   breaker.OutcomeTransportError,
					retryable: true,
				}
			}
			return nil, &preCommitError{
				err:       readErr,
				outcome:   breaker.OutcomeTransportError,
				retryable: true,
			}
		}
	}
}

// commitAndStream executes Phase 2 after commit. It receives NO candidate list and NO
// retry loop, making post-commit retry structurally impossible (TRAP-01).
func (rt *meshRouter) commitAndStream(
	snap *routingSnapshot,
	w http.ResponseWriter,
	r *http.Request,
	res *preCommitResult,
	cand Candidate,
	canaryDec canary.Decision,
	prefixKeys []BlockHash,
	releaseAttempt func(),
	releasePrefill func(),
	fallbackModelID string,
) {
	// Release prefill token admission budget immediately upon TTFT / first SSE frame commit
	// so long decode streams do not hold GPU prefill capacity.
	if releasePrefill != nil {
		releasePrefill()
	}

	rt.stats.activeStreams.Add(1)
	defer func() {
		rt.stats.activeStreams.Add(-1)
		res.cancelUpstream()
		_ = res.resp.Body.Close()
		releaseAttempt()
	}()

	sliceID := cand.Slice.SliceID

	// TRAP-07: Record streaming prefix affinity ONLY once first semantic token arrived on healthy HTTP 200.
	if res.isSSE && res.seenSemantic && res.resp.StatusCode == http.StatusOK &&
		!canaryDec.RolledBack && rt.prefix != nil && len(prefixKeys) > 0 {
		rt.prefix.Record(sliceID, prefixKeys)
	}

	copySafeResponseHeaders(w.Header(), res.resp.Header, res.isSSE)
	if snap.exposeDebugHeaders() {
		w.Header().Set(HeaderSelectedNode, cand.Node.NodeID)
		w.Header().Set(HeaderSelectedPool, cand.Pool.PoolID)
		w.Header().Set(HeaderSelectedSlice, sliceID)
		w.Header().Set(HeaderSelectedVendor, string(cand.Pool.Vendor))
		w.Header().Set(HeaderRecoveryRole, string(recovery.NormalizeRecoveryRole(cand.Pool.RecoveryRole)))
		w.Header().Set(HeaderMeshState, strings.ToLower(string(rt.operationalStateWithSnap(snap))))
		if canaryDec.Role != "" && canaryDec.Role != canary.RoleNone {
			w.Header().Set(HeaderCanaryRole, string(canaryDec.Role))
		}
		if fallbackModelID != "" {
			w.Header().Set(HeaderFallbackModel, fallbackModelID)
		}
	}

	rc := http.NewResponseController(w)
	downstreamTimeout := snap.downstreamWriteTimeout()

	// COMMIT BARRIER: write HTTP status header and initial buffered chunk.
	setDownstreamDeadline(rc, downstreamTimeout)
	w.WriteHeader(res.resp.StatusCode)
	if len(res.preCommitBuf) > 0 {
		if _, writeErr := w.Write(res.preCommitBuf); writeErr != nil {
			clearDownstreamDeadline(rc)
			rt.stats.clientCancellations.Add(1)
			rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
				breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
			return
		}
		if res.isSSE {
			_ = rc.Flush()
		}
	}
	clearDownstreamDeadline(rc)

	if res.alreadyEOF {
		rt.finishCommittedOutcome(res, cand, canaryDec, prefixKeys)
		return
	}

	bufPtr := borrowProxyBuf()
	defer releaseProxyBuf(bufPtr)
	buf := *bufPtr

	if !res.isSSE {
		rt.streamNonSSEBody(snap, w, r, rc, res, cand, canaryDec, prefixKeys, buf, downstreamTimeout)
		return
	}

	// Post-commit SSE streaming loop with upstream read-only TBT budget accounting (TRAP-05).
	tbtSumMs := res.tbtSumMs
	tbtCount := res.tbtCount
	lastTokenAt := res.lastTokenAt

	onPostLine := func(line, _ []byte) error {
		kind := res.classifier.ClassifyLine(line)
		res.watchdog.OnFrame(kind)
		if kind == breaker.SSEFrameSemanticToken {
			now := rt.clock()
			if !lastTokenAt.IsZero() {
				deltaMs := float64(now.Sub(lastTokenAt).Microseconds()) / 1000.0
				if deltaMs > 0 {
					tbtSumMs += deltaMs
					tbtCount++
				}
			}
			lastTokenAt = now
		}
		return nil
	}

	abortPostCommit := func(kind breaker.OutcomeKind) {
		rt.stats.postFirstByteAborts.Add(1)
		if rt.prefix != nil && len(prefixKeys) > 0 {
			rt.prefix.EvictKeysForSlice(sliceID, prefixKeys)
		}
		if r.Context().Err() == nil {
			setDownstreamDeadline(rc, min(downstreamTimeout, 2*time.Second))
			_, _ = w.Write(terminalStreamAbortEvent)
			_ = rc.Flush()
			clearDownstreamDeadline(rc)
		}
		res.cancelUpstream()
		_ = res.resp.Body.Close()

		avgTBT := 0.0
		if tbtCount > 0 {
			avgTBT = tbtSumMs / float64(tbtCount)
		}
		rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
			breaker.RequestOutcome{
				Kind:       kind,
				StatusCode: res.resp.StatusCode,
				TTFTMs:     res.ttftMs,
				TBTMs:      avgTBT,
				ObservedAt: rt.clock(),
			}, res.ttftMs, avgTBT)
	}

	for {
		if r.Context().Err() != nil {
			rt.stats.clientCancellations.Add(1)
			rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
				breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
			return
		}

		rem := res.watchdog.BeforeRead()
		if rem <= 0 && !res.watchdog.Disarmed() {
			abortPostCommit(res.watchdog.TimeoutOutcome())
			return
		}

		var timedOut atomic.Bool
		timer := time.AfterFunc(rem, func() {
			timedOut.Store(true)
			res.cancelUpstream()
		})
		t0 := rt.clock()
		n, readErr := res.resp.Body.Read(buf)
		elapsed := rt.clock().Sub(t0)
		timer.Stop()

		if timedOut.Load() && r.Context().Err() == nil && elapsed < rem {
			elapsed = rem
		}
		// TRAP-05: Only upstream Read() time is subtracted from watchdog budget.
		res.watchdog.AfterRead(elapsed)

		if r.Context().Err() != nil {
			rt.stats.clientCancellations.Add(1)
			rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
				breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
			return
		}

		if n > 0 {
			if feedErr := res.parser.Feed(buf[:n], onPostLine, nil); feedErr != nil {
				abortPostCommit(breaker.OutcomeTransportError)
				return
			}

			// Downstream write is strictly outside watchdog accounting and governed by its own deadline.
			setDownstreamDeadline(rc, downstreamTimeout)
			_, writeErr := w.Write(buf[:n])
			if writeErr == nil {
				_ = rc.Flush()
			}
			clearDownstreamDeadline(rc)

			if writeErr != nil {
				rt.stats.clientCancellations.Add(1)
				rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
					breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
				return
			}
		}

		if res.watchdog.TimedOut() {
			abortPostCommit(res.watchdog.TimeoutOutcome())
			return
		}

		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				_ = res.parser.FlushEOF(onPostLine)
				res.watchdog.OnFrame(res.classifier.FlushEvent())
				res.tbtSumMs = tbtSumMs
				res.tbtCount = tbtCount
				rt.finishCommittedOutcome(res, cand, canaryDec, prefixKeys)
				return
			}

			if res.watchdog.Disarmed() {
				res.tbtSumMs = tbtSumMs
				res.tbtCount = tbtCount
				rt.finishCommittedOutcome(res, cand, canaryDec, prefixKeys)
				return
			}

			outcomeKind := breaker.OutcomeTransportError
			if timedOut.Load() {
				outcomeKind = res.watchdog.TimeoutOutcome()
			}
			abortPostCommit(outcomeKind)
			return
		}
	}
}

func (rt *meshRouter) streamNonSSEBody(
	snap *routingSnapshot,
	w http.ResponseWriter,
	r *http.Request,
	rc *http.ResponseController,
	res *preCommitResult,
	cand Candidate,
	canaryDec canary.Decision,
	prefixKeys []BlockHash,
	buf []byte,
	downstreamTimeout time.Duration,
) {
	sliceID := cand.Slice.SliceID
	readTimeout := snap.effectiveTTFTTimeout(cand)

	for {
		if r.Context().Err() != nil {
			rt.stats.clientCancellations.Add(1)
			rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
				breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
			return
		}

		timer := time.AfterFunc(readTimeout, res.cancelUpstream)
		n, readErr := res.resp.Body.Read(buf)
		timer.Stop()

		if r.Context().Err() != nil {
			rt.stats.clientCancellations.Add(1)
			rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
				breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
			return
		}

		if n > 0 {
			setDownstreamDeadline(rc, downstreamTimeout)
			_, writeErr := w.Write(buf[:n])
			clearDownstreamDeadline(rc)
			if writeErr != nil {
				rt.stats.clientCancellations.Add(1)
				rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
					breaker.RequestOutcome{Kind: breaker.OutcomeClientCanceled, ObservedAt: rt.clock()}, 0, 0)
				return
			}
		}

		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				rt.finishCommittedOutcome(res, cand, canaryDec, prefixKeys)
				return
			}
			rt.stats.postFirstByteAborts.Add(1)
			rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
				breaker.RequestOutcome{
					Kind:       breaker.OutcomeTransportError,
					StatusCode: res.resp.StatusCode,
					ObservedAt: rt.clock(),
				}, res.ttftMs, 0)
			return
		}
	}
}

func (rt *meshRouter) finishCommittedOutcome(
	res *preCommitResult,
	cand Candidate,
	canaryDec canary.Decision,
	prefixKeys []BlockHash,
) {
	sliceID := cand.Slice.SliceID
	avgTBT := 0.0
	if res.tbtCount > 0 {
		avgTBT = res.tbtSumMs / float64(res.tbtCount)
	}

	switch {
	case res.resp.StatusCode >= http.StatusOK && res.resp.StatusCode < http.StatusMultipleChoices:
		// TRAP-07: Non-streaming prefix affinity is recorded only on HTTP 200 completion.
		if !res.isSSE && res.resp.StatusCode == http.StatusOK && !canaryDec.RolledBack &&
			rt.prefix != nil && len(prefixKeys) > 0 {
			rt.prefix.Record(sliceID, prefixKeys)
		}
		rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
			breaker.RequestOutcome{
				Kind:       breaker.OutcomeSuccess,
				StatusCode: res.resp.StatusCode,
				TTFTMs:     res.ttftMs,
				TBTMs:      avgTBT,
				ObservedAt: rt.clock(),
			}, res.ttftMs, avgTBT)

	case res.resp.StatusCode >= http.StatusInternalServerError:
		rt.recordOutcome(sliceID, canaryDec.ExperimentID, canaryDec.Role,
			breaker.RequestOutcome{
				Kind:       breaker.OutcomeHTTP5xx,
				StatusCode: res.resp.StatusCode,
				TTFTMs:     res.ttftMs,
				TBTMs:      avgTBT,
				ObservedAt: rt.clock(),
			}, res.ttftMs, avgTBT)
	default:
		// 4xx client errors do not penalize healthy backend circuits.
	}
}

func (rt *meshRouter) recordOutcome(
	sliceID string,
	experimentID string,
	canaryRole canary.Role,
	outcome breaker.RequestOutcome,
	ttftMs float64,
	tbtMs float64,
) {
	if outcome.Kind == breaker.OutcomeClientCanceled {
		return
	}
	if rt.breakers != nil {
		rt.breakers.RecordOutcome(sliceID, outcome)
	}
	if rt.metrics != nil && outcome.Kind == breaker.OutcomeSuccess && (ttftMs > 0 || tbtMs > 0) {
		rt.metrics.ObserveProxyLatency(sliceID, ttftMs, tbtMs)
	}
	if rt.canaries != nil && experimentID != "" &&
		(canaryRole == canary.RoleBaseline || canaryRole == canary.RoleCanary) {
		isZombie := outcome.Kind == breaker.OutcomeTTFTZombie || outcome.Kind == breaker.OutcomeTBTZombie
		isErr := outcome.Kind != breaker.OutcomeSuccess
		rt.canaries.RecordOutcome(experimentID, canary.OutcomeSample{
			Role:         canaryRole,
			IsShadow:     false,
			IsError:      isErr,
			IsZombieTrip: isZombie,
			TTFTMs:       ttftMs,
			TBTMs:        tbtMs,
			ObservedAt:   outcome.ObservedAt,
		})
	}
}

func (rt *meshRouter) maybeDispatchShadow(snap *routingSnapshot, r *http.Request, reqBody []byte, dec canary.Decision) {
	shadowCands := snap.poolCandidates[dec.ShadowPoolID]
	if len(shadowCands) == 0 {
		return
	}

	// Rotate across shadow pool slices via round-robin instead of always pinning index 0.
	startIdx := int((rt.shadowRR.Add(1)-1)&0x7fffffff) % len(shadowCands)
	var chosen *Candidate
	for offset := 0; offset < len(shadowCands); offset++ {
		idx := (startIdx + offset) % len(shadowCands)
		sid := shadowCands[idx].Slice.SliceID
		if rt.breakers != nil {
			if st, ok := rt.breakers.Status(sid); ok && st.State != breaker.StateClosed {
				continue
			}
		}
		chosen = &shadowCands[idx]
		break
	}
	if chosen == nil {
		return
	}

	corrID := strings.TrimSpace(r.Header.Get("X-Request-ID"))
	if corrID == "" {
		corrID = "mbm-" + strconv.FormatUint(rt.reqSeq.Add(1), 10)
	}

	shadowHeaders := r.Header.Clone()
	if !snap.trustInternalRoutingHeaders() {
		// Prevent untrusted callers from suppressing shadow dispatch or spoofing internal routing headers.
		for rawKey := range shadowHeaders {
			if isInternalRoutingHeader(snap, textproto.CanonicalMIMEHeaderKey(rawKey)) {
				shadowHeaders.Del(rawKey)
			}
		}
	}

	rt.canaries.DispatchShadow(canary.ShadowRequest{
		ExperimentID:  dec.ExperimentID,
		TargetPoolID:  dec.ShadowPoolID,
		TargetSlice:   chosen.Slice,
		UpstreamModel: chosen.Pool.UpstreamModelID,
		Method:        r.Method,
		Path:          r.URL.Path,
		RawQuery:      r.URL.RawQuery,
		Headers:       shadowHeaders,
		Body:          reqBody,
		CorrelationID: corrID,
	})
}

func isInternalRoutingHeader(snap *routingSnapshot, canon string) bool {
	if strings.HasPrefix(strings.ToLower(canon), "x-magicbox-") ||
		canon == textproto.CanonicalMIMEHeaderKey(HeaderVendorPinAlias) {
		return true
	}
	if snap != nil {
		if h := strings.TrimSpace(snap.stickySessionHeader()); h != "" && canon == textproto.CanonicalMIMEHeaderKey(h) {
			return true
		}
		if h := strings.TrimSpace(snap.canaryOverrideHeader()); h != "" && canon == textproto.CanonicalMIMEHeaderKey(h) {
			return true
		}
		if snap.cfg != nil {
			if h := strings.TrimSpace(snap.cfg.Routing.VendorPinHeader); h != "" && canon == textproto.CanonicalMIMEHeaderKey(h) {
				return true
			}
		}
	}
	return false
}

func (rt *meshRouter) populateUpstreamHeaders(snap *routingSnapshot, dst, src http.Header, reqPath, apiKeyEnv string) {
	connTokens := collectConnectionTokens(src)
	stripInternal := !snap.trustInternalRoutingHeaders()

	for rawKey, vals := range src {
		canon := textproto.CanonicalMIMEHeaderKey(rawKey)
		if hopByHopHeaders[canon] || strippedClientAuthHeaders[canon] || connTokens[canon] {
			continue
		}
		if stripInternal && isInternalRoutingHeader(snap, canon) {
			continue
		}
		for _, v := range vals {
			dst.Add(canon, v)
		}
	}

	if dst.Get("Content-Type") == "" {
		dst.Set("Content-Type", "application/json")
	}

	isAnthropic := strings.HasPrefix(strings.TrimSpace(reqPath), "/v1/messages") ||
		strings.TrimSpace(src.Get("Anthropic-Version")) != ""
	if isAnthropic && dst.Get("Anthropic-Version") == "" {
		dst.Set("Anthropic-Version", "2023-06-01")
	}

	if apiKeyEnv != "" {
		if token, ok := rt.envLookup(apiKeyEnv); ok && token != "" {
			if isAnthropic {
				dst.Set("x-api-key", token)
			} else {
				dst.Set("Authorization", "Bearer "+token)
			}
		}
	}
}

func copySafeResponseHeaders(dst, src http.Header, isSSE bool) {
	connTokens := collectConnectionTokens(src)
	for rawKey, vals := range src {
		canon := textproto.CanonicalMIMEHeaderKey(rawKey)
		if hopByHopHeaders[canon] || connTokens[canon] {
			continue
		}
		if isSSE && canon == "Content-Length" {
			continue
		}
		for _, v := range vals {
			dst.Add(canon, v)
		}
	}
}

func collectConnectionTokens(h http.Header) map[string]bool {
	var tokens map[string]bool
	for _, raw := range h.Values("Connection") {
		for _, part := range strings.Split(raw, ",") {
			cleaned := textproto.CanonicalMIMEHeaderKey(strings.TrimSpace(part))
			if cleaned != "" {
				if tokens == nil {
					tokens = make(map[string]bool, 4)
				}
				tokens[cleaned] = true
			}
		}
	}
	return tokens
}

func rewriteTopLevelModel(reqBody []byte, upstreamModel string) ([]byte, error) {
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(reqBody, &payload); err != nil {
		return nil, fmt.Errorf("parse JSON for model rewrite: %w", err)
	}
	encoded, err := json.Marshal(upstreamModel)
	if err != nil {
		return nil, fmt.Errorf("encode upstream model: %w", err)
	}
	payload["model"] = json.RawMessage(encoded)
	return json.Marshal(payload)
}

func buildUpstreamURL(endpoint, path, rawQuery string) string {
	base := strings.TrimRight(endpoint, "/")
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	if rawQuery != "" {
		return base + path + "?" + rawQuery
	}
	return base + path
}

func isRetryableStatus(code int) bool {
	switch code {
	case http.StatusTooManyRequests,
		http.StatusInternalServerError,
		http.StatusBadGateway,
		http.StatusServiceUnavailable,
		http.StatusGatewayTimeout:
		return true
	default:
		return false
	}
}

func endpointKindToProtocol(endpointKind string) string {
	switch endpointKind {
	case "chat":
		return "openai_chat"
	case "comp":
		return "openai_completions"
	case "embed":
		return "openai_embeddings"
	case "messages", "messages_count_tokens":
		return "anthropic_messages"
	default:
		return ""
	}
}

func estimateRequestTokens(meta inferenceMeta) int {
	rawBytes := len(meta.Messages) + len(meta.System) + len(meta.Prompt) + len(meta.Input)
	estPrompt := rawBytes / 4
	if rawBytes > 0 && estPrompt < 1 {
		estPrompt = 1
	}
	gen := meta.MaxTokens
	if meta.MaxCompletionTokens > gen {
		gen = meta.MaxCompletionTokens
	}
	if gen < 0 {
		gen = 0
	}
	return estPrompt + gen
}

func filterCandidatesByMaxContext(cands []Candidate, estTokens int) []Candidate {
	if len(cands) <= 1 || estTokens <= 0 {
		return cands
	}
	fitting := make([]Candidate, 0, len(cands))
	for _, c := range cands {
		if c.Slice.MaxContextTokens <= 0 || c.Slice.MaxContextTokens >= estTokens {
			fitting = append(fitting, c)
		}
	}
	if len(fitting) == 0 {
		// All slices are smaller than estTokens: retain all candidates so upstream returns authoritative error.
		return cands
	}
	return fitting
}

func filterCandidatesByServingRole(cands []Candidate, endpointKind, requestedRoleHeader string) []Candidate {
	if len(cands) <= 1 {
		return cands
	}
	reqRole := strings.ToLower(strings.TrimSpace(requestedRoleHeader))
	if reqRole == "prefill" || reqRole == "decode" || reqRole == "unified" {
		matched := make([]Candidate, 0, len(cands))
		for _, c := range cands {
			role := normalizeServingRole(c.Slice.ServingRole)
			if role == reqRole || role == "unified" {
				matched = append(matched, c)
			}
		}
		if len(matched) > 0 {
			return matched
		}
		return cands
	}

	if endpointKind == "embed" {
		// Embeddings prefer unified or prefill slices over decode-only slices.
		matched := make([]Candidate, 0, len(cands))
		for _, c := range cands {
			role := normalizeServingRole(c.Slice.ServingRole)
			if role == "unified" || role == "prefill" {
				matched = append(matched, c)
			}
		}
		if len(matched) > 0 {
			return matched
		}
		return cands
	}

	// Generative endpoints prefer unified slices; if a disaggregated pool has only
	// prefill/decode slices, fall back cleanly to decode (or all candidates).
	unified := make([]Candidate, 0, len(cands))
	decode := make([]Candidate, 0, len(cands))
	for _, c := range cands {
		switch normalizeServingRole(c.Slice.ServingRole) {
		case "unified":
			unified = append(unified, c)
		case "decode":
			decode = append(decode, c)
		}
	}
	if len(unified) > 0 {
		return unified
	}
	if len(decode) > 0 {
		return decode
	}
	return cands
}

func normalizeServingRole(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "prefill":
		return "prefill"
	case "decode":
		return "decode"
	default:
		return "unified"
	}
}

func filterCandidatesByVendor(cands []Candidate, vendor planner.Vendor) []Candidate {
	out := make([]Candidate, 0, len(cands))
	for _, c := range cands {
		if c.Pool.Vendor == vendor {
			out = append(out, c)
		}
	}
	return out
}

func isJSONSSELine(line []byte) bool {
	payload, ok := ParseSSEDataField(line)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(payload)
	return len(trimmed) > 0 && trimmed[0] == '{'
}

func setDownstreamDeadline(rc *http.ResponseController, timeout time.Duration) {
	if rc == nil || timeout <= 0 {
		return
	}
	_ = rc.SetWriteDeadline(time.Now().Add(timeout))
}

func clearDownstreamDeadline(rc *http.ResponseController) {
	if rc == nil {
		return
	}
	_ = rc.SetWriteDeadline(time.Time{})
}

func filterCandidatesByPool(cands []Candidate, poolID string) []Candidate {
	out := make([]Candidate, 0, len(cands))
	for _, c := range cands {
		if c.Pool.PoolID == poolID {
			out = append(out, c)
		}
	}
	return out
}

func filterCandidatesByRecoveryRole(cands []Candidate, role planner.RecoveryRole) []Candidate {
	target := recovery.NormalizeRecoveryRole(role)
	out := make([]Candidate, 0, len(cands))
	for _, c := range cands {
		if recovery.NormalizeRecoveryRole(c.Pool.RecoveryRole) == target {
			out = append(out, c)
		}
	}
	return out
}

func (rt *meshRouter) isSliceRoutableForRecovery(sliceID string) bool {
	if rt.residency != nil && !rt.residency.IsActive(sliceID) {
		return false
	}
	if rt.breakers != nil {
		if st, ok := rt.breakers.Status(sliceID); ok {
			if st.State == breaker.StateOpen || st.State == breaker.StateDraining {
				return false
			}
		}
	}
	return true
}

func (rt *meshRouter) computeRecoveryTierHealth(cands []Candidate) map[planner.RecoveryRole]bool {
	health := make(map[planner.RecoveryRole]bool, len(recovery.RecoveryTierOrder))
	for _, c := range cands {
		role := recovery.NormalizeRecoveryRole(c.Pool.RecoveryRole)
		if health[role] {
			continue
		}
		if rt.isSliceRoutableForRecovery(c.Slice.SliceID) {
			health[role] = true
		}
	}
	return health
}

func parseBoolHeader(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "true", "1", "yes":
		return true
	default:
		return false
	}
}
