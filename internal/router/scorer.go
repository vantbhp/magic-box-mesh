// SPDX-License-Identifier: Apache-2.0

package router

import (
	"cmp"
	"math"
	"slices"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

const (
	defaultWCache           = 0.35
	defaultWQueue           = 0.55
	defaultWCost            = 0.10
	defaultKVSoftCap        = 0.80
	defaultKVHardCap        = 0.95
	defaultMaxQueueRef      = 16
	defaultEpsilonBand      = 0.02
	defaultLatencyRefTTFTMs = 1000.0
	defaultLatencyRefTBTMs  = 50.0
	degradedSoftPenalty     = 0.50
	costSpanEpsilon         = 1e-9
	kvFallbackTieEps        = 1e-6
)

var defaultCostTierScores = map[planner.CostTier]float64{
	planner.CostSpotBurst: 0.15,
	planner.CostEconomy:   0.35,
	planner.CostWorkhorse: 0.65,
	planner.CostFlagship:  1.00,
}

type effectiveLaneRatios struct {
	lane            planner.SLATier
	kvCapRatio      float64
	queueCapRatio   float64
	prefillCapRatio float64
	active          bool
}

func resolvePriorityLaneRatios(pl *planner.PriorityLanesConfig, tier planner.SLATier) effectiveLaneRatios {
	if tier == "" {
		tier = planner.SLAStandard
	}
	res := effectiveLaneRatios{
		lane:            tier,
		kvCapRatio:      1.0,
		queueCapRatio:   1.0,
		prefillCapRatio: 1.0,
		active:          false,
	}
	if pl == nil {
		return res
	}
	if !pl.Enabled && pl.Realtime == nil && pl.Standard == nil && pl.Batch == nil {
		return res
	}

	res.active = true
	var defaultRatio float64
	var budget *planner.PriorityLaneBudget
	switch tier {
	case planner.SLARealtime:
		defaultRatio = 1.0
		budget = pl.Realtime
	case planner.SLABatch:
		defaultRatio = 0.75
		budget = pl.Batch
	default:
		defaultRatio = 0.90
		budget = pl.Standard
	}

	res.kvCapRatio = defaultRatio
	res.queueCapRatio = defaultRatio
	res.prefillCapRatio = defaultRatio
	if budget != nil {
		if isFinite(budget.KVCapRatio) && budget.KVCapRatio > 0 && budget.KVCapRatio <= 1.0 {
			res.kvCapRatio = budget.KVCapRatio
		}
		if isFinite(budget.QueueCapRatio) && budget.QueueCapRatio > 0 && budget.QueueCapRatio <= 1.0 {
			res.queueCapRatio = budget.QueueCapRatio
		}
		if isFinite(budget.PrefillCapRatio) && budget.PrefillCapRatio > 0 && budget.PrefillCapRatio <= 1.0 {
			res.prefillCapRatio = budget.PrefillCapRatio
		}
	}
	return res
}

func scalePositiveCap(capVal int, ratio float64, active bool) int {
	if capVal <= 0 || !active {
		return capVal
	}
	scaled := int(math.Floor(float64(capVal) * ratio))
	if scaled < 1 {
		scaled = 1
	}
	return scaled
}

func effectiveSlicePrefillCaps(sl planner.SliceConfig, norm planner.NormalizationConfig, laneRatios effectiveLaneRatios) (softCap, hardCap int) {
	softCap = sl.PrefillTokensSoftCap
	if softCap <= 0 {
		softCap = norm.PrefillTokensSoftCap
	}
	hardCap = sl.MaxPrefillTokensInFlight
	if hardCap <= 0 {
		hardCap = norm.MaxPrefillTokensInFlight
	}
	softCap = scalePositiveCap(softCap, laneRatios.prefillCapRatio, laneRatios.active)
	hardCap = scalePositiveCap(hardCap, laneRatios.prefillCapRatio, laneRatios.active)
	if softCap > 0 && hardCap > 0 && softCap > hardCap {
		softCap = hardCap
	}
	return softCap, hardCap
}

type scoreOptions struct {
	breakers       breaker.BreakerController
	residency      *ResidencyManager
	estPrefillToks int64
	laneRatios     effectiveLaneRatios
}

type candidateTelemetry struct {
	cand                 Candidate
	effectiveQueue       float64
	scrapedWaiting       float64
	kvUsage              float64
	hasKV                bool
	observedTTFTMs       float64
	observedTBTMs        float64
	degraded             bool
	queueSoftCap         int
	queueHardCap         int
	prefillSoftCap       int
	prefillHardCap       int
	currentPrefillTokens int64
	estPrefillTokens     int64
	prefillSaturated     bool
	saturated            bool
	rejectReason         string
	satRatio             float64
}

type scoreEvaluation struct {
	scored          []ScoredCandidate
	saturated       []ScoredCandidate
	mustFailFast429 bool
}

// ScoreCandidates evaluates the composite routing score:
//
//	Score(r, n) = w_cache*PrefixMatch(r, n) - w_queue*NormQueueDepth(n) - w_cost*NormCostTier(n) - w_latency*NormLatency(n)
//
// with delta-reconciled EffectiveQueue, KV and queue soft ramp + hard-cap admission gating,
// pool-relative NormCostTier, and strict NaN/±Inf immunity (TRAP-04, TRAP-11).
func ScoreCandidates(
	candidates []Candidate,
	prefixScores map[string]float64,
	metrics telemetry.MetricsStore,
	weights planner.ScoreWeights,
	norm planner.NormalizationConfig,
	now time.Time,
) []ScoredCandidate {
	eval := scoreCandidatesWithOptions(candidates, prefixScores, metrics, weights, norm, now, scoreOptions{})
	return eval.scored
}

func scoreCandidatesWithOptions(
	candidates []Candidate,
	prefixScores map[string]float64,
	metrics telemetry.MetricsStore,
	weights planner.ScoreWeights,
	norm planner.NormalizationConfig,
	now time.Time,
	opts scoreOptions,
) scoreEvaluation {
	if len(candidates) == 0 {
		return scoreEvaluation{}
	}

	wCache := sanitizeNonNegFloat(weights.WCache, 0)
	wQueue := sanitizeNonNegFloat(weights.WQueue, 0)
	wCost := sanitizeNonNegFloat(weights.WCost, 0)
	wLatency := sanitizeNonNegFloat(weights.WLatency, 0)
	if wCache == 0 && wQueue == 0 && wCost == 0 && wLatency == 0 {
		wCache = defaultWCache
		wQueue = defaultWQueue
		wCost = defaultWCost
	}

	kvSoftCap := sanitizeClampFloat(norm.KVSoftCap, 0, 1, defaultKVSoftCap)
	kvHardCap := sanitizeClampFloat(norm.KVHardCap, 0, 1, defaultKVHardCap)
	if kvSoftCap <= 0 {
		kvSoftCap = defaultKVSoftCap
	}
	if kvHardCap <= kvSoftCap {
		kvHardCap = defaultKVHardCap
		if kvHardCap <= kvSoftCap {
			kvSoftCap = defaultKVSoftCap
			kvHardCap = defaultKVHardCap
		}
	}
	if opts.laneRatios.active {
		kvSoftCap = clamp01(kvSoftCap * opts.laneRatios.kvCapRatio)
		kvHardCap = clamp01(kvHardCap * opts.laneRatios.kvCapRatio)
	}

	maxQueueDefault := norm.MaxQueueRef
	if maxQueueDefault <= 0 {
		maxQueueDefault = defaultMaxQueueRef
	}

	refTTFT := norm.LatencyRefTTFTMs
	if !isFinite(refTTFT) || refTTFT <= 0 {
		refTTFT = defaultLatencyRefTTFTMs
	}
	refTBT := norm.LatencyRefTBTMs
	if !isFinite(refTBT) || refTBT <= 0 {
		refTBT = defaultLatencyRefTBTMs
	}

	estPrefill := max(int64(0), opts.estPrefillToks)

	allTelemetry := make([]candidateTelemetry, 0, len(candidates))
	eligible := make([]candidateTelemetry, 0, len(candidates))
	saturatedList := make([]candidateTelemetry, 0)
	anyPrefillSaturated := false

	for _, cand := range candidates {
		sliceID := cand.Slice.SliceID

		// Exclude non-ACTIVE residency slices (DRAINING, SLEEPING_L1, SLEEPING_L2, WAKING, COLD).
		if opts.residency != nil && !opts.residency.IsActive(sliceID) {
			continue
		}

		var localInFlight float64
		var currentPrefillTokens int64
		var snap telemetry.SliceMetricsSnapshot
		var hasSnap bool
		var fresh bool

		if metrics != nil {
			li := metrics.LocalInFlight(sliceID)
			if li > 0 {
				localInFlight = float64(li)
			}
			currentPrefillTokens = max(int64(0), metrics.LocalPrefillTokensInFlight(sliceID))
			snap, hasSnap = metrics.Get(sliceID)
			if hasSnap {
				if now.IsZero() {
					fresh = snap.Fresh && snap.ScrapeOK
				} else {
					fresh = snap.ScrapeOK && metrics.IsFresh(sliceID, now)
				}
			}
		}

		effectiveQueue := localInFlight
		scrapedWaiting := 0.0
		if fresh {
			scrapedRunning := sanitizeNonNegFloat(snap.ScrapedRunning, 0)
			scrapedWaiting = sanitizeNonNegFloat(snap.ScrapedWaiting, 0)
			baseline := float64(max(0, snap.BaselineInFlight))
			reconciled := scrapedRunning + scrapedWaiting + (localInFlight - baseline)
			if !isFinite(reconciled) {
				reconciled = localInFlight
			}
			effectiveQueue = math.Max(localInFlight, reconciled)
		}

		kvUsage := -1.0
		hasKV := false
		if fresh && snap.HasKVUsage && isFinite(snap.KVUsage) && snap.KVUsage >= 0 {
			kvUsage = clamp01(snap.KVUsage)
			hasKV = true
		}

		observedTTFT := 0.0
		observedTBT := 0.0
		if hasSnap {
			if isFinite(snap.ObservedTTFTMs) && snap.ObservedTTFTMs > 0 {
				observedTTFT = snap.ObservedTTFTMs
			}
			if isFinite(snap.ObservedTBTMs) && snap.ObservedTBTMs > 0 {
				observedTBT = snap.ObservedTBTMs
			}
		}

		degraded := false
		if opts.breakers != nil {
			if st, ok := opts.breakers.Status(sliceID); ok && st.Degraded {
				degraded = true
			}
		}

		qSoft := cand.Slice.QueueSoftCap
		if qSoft <= 0 {
			qSoft = norm.QueueSoftCap
		}
		qHard := cand.Slice.QueueHardCap
		if qHard <= 0 {
			qHard = norm.QueueHardCap
		}
		qSoft = scalePositiveCap(qSoft, opts.laneRatios.queueCapRatio, opts.laneRatios.active)
		qHard = scalePositiveCap(qHard, opts.laneRatios.queueCapRatio, opts.laneRatios.active)
		if qSoft > 0 && qHard > 1 && qSoft >= qHard {
			qSoft = qHard - 1
		}

		pfSoft, pfHard := effectiveSlicePrefillCaps(cand.Slice, norm, opts.laneRatios)

		kvSat := hasKV && kvUsage >= kvHardCap
		qForCap := math.Max(scrapedWaiting, effectiveQueue)
		qSat := qHard > 0 && (scrapedWaiting >= float64(qHard) || effectiveQueue >= float64(qHard))
		pfSat := pfHard > 0 && currentPrefillTokens+estPrefill > int64(pfHard)
		saturated := kvSat || qSat || pfSat
		if pfSat {
			anyPrefillSaturated = true
		}

		rejectReason := ""
		switch {
		case kvSat && qSat && pfSat:
			rejectReason = "kv_queue_and_prefill_hard_cap"
		case kvSat && qSat:
			rejectReason = "kv_and_queue_hard_cap"
		case kvSat && pfSat:
			rejectReason = "kv_and_prefill_hard_cap"
		case qSat && pfSat:
			rejectReason = "queue_and_prefill_hard_cap"
		case kvSat:
			rejectReason = "kv_hard_cap"
		case qSat:
			rejectReason = "queue_hard_cap"
		case pfSat:
			rejectReason = "prefill_token_hard_cap"
		}

		satRatio := 0.0
		if hasKV && kvHardCap > 0 {
			satRatio = kvUsage / kvHardCap
		}
		if qHard > 0 {
			qRatio := qForCap / float64(qHard)
			if qRatio > satRatio {
				satRatio = qRatio
			}
		}
		if pfHard > 0 {
			pfRatio := float64(currentPrefillTokens+estPrefill) / float64(pfHard)
			if pfRatio > satRatio {
				satRatio = pfRatio
			}
		}

		ct := candidateTelemetry{
			cand:                 cand,
			effectiveQueue:       effectiveQueue,
			scrapedWaiting:       scrapedWaiting,
			kvUsage:              kvUsage,
			hasKV:                hasKV,
			observedTTFTMs:       observedTTFT,
			observedTBTMs:        observedTBT,
			degraded:             degraded,
			queueSoftCap:         qSoft,
			queueHardCap:         qHard,
			prefillSoftCap:       pfSoft,
			prefillHardCap:       pfHard,
			currentPrefillTokens: currentPrefillTokens,
			estPrefillTokens:     estPrefill,
			prefillSaturated:     pfSat,
			saturated:            saturated,
			rejectReason:         rejectReason,
			satRatio:             satRatio,
		}
		allTelemetry = append(allTelemetry, ct)
		if saturated {
			saturatedList = append(saturatedList, ct)
		} else {
			eligible = append(eligible, ct)
		}
	}

	scoredSaturated := scoreSubset(saturatedList, prefixScores, wCache, wQueue, wCost, wLatency, kvSoftCap, kvHardCap, maxQueueDefault, refTTFT, refTBT, norm)

	laneShedding := opts.laneRatios.active &&
		(opts.laneRatios.kvCapRatio < 1.0 || opts.laneRatios.queueCapRatio < 1.0 || opts.laneRatios.prefillCapRatio < 1.0)
	mustFailFast := norm.FailFastOnAllSaturated || anyPrefillSaturated || laneShedding

	// Hard-cap saturation fallback: fail fast if configured (or when prefill cap / lower-priority
	// lane shedding triggered), otherwise degrade gracefully to the least-saturated subset.
	if len(eligible) == 0 {
		if mustFailFast {
			return scoreEvaluation{
				scored:          nil,
				saturated:       scoredSaturated,
				mustFailFast429: true,
			}
		}
		eligible = selectLeastSaturatedSubset(allTelemetry)
	}

	scoredEligible := scoreSubset(eligible, prefixScores, wCache, wQueue, wCost, wLatency, kvSoftCap, kvHardCap, maxQueueDefault, refTTFT, refTBT, norm)
	return scoreEvaluation{
		scored:          scoredEligible,
		saturated:       scoredSaturated,
		mustFailFast429: mustFailFast,
	}
}

func selectLeastSaturatedSubset(all []candidateTelemetry) []candidateTelemetry {
	if len(all) == 0 {
		return nil
	}
	minRatio := all[0].satRatio
	for i := 1; i < len(all); i++ {
		if all[i].satRatio < minRatio {
			minRatio = all[i].satRatio
		}
	}
	out := make([]candidateTelemetry, 0, len(all))
	for _, ct := range all {
		if ct.satRatio <= minRatio+kvFallbackTieEps {
			out = append(out, ct)
		}
	}
	return out
}

func scoreSubset(
	subset []candidateTelemetry,
	prefixScores map[string]float64,
	wCache, wQueue, wCost, wLatency float64,
	kvSoftCap, kvHardCap float64,
	maxQueueDefault int,
	refTTFT, refTBT float64,
	norm planner.NormalizationConfig,
) []ScoredCandidate {
	if len(subset) == 0 {
		return nil
	}

	// Cost normalization:
	// 1. When CostUSDHrBounds (MaxUSDHr > MinUSDHr) is configured and a node specifies
	//    HourlyUSD, normalize directly via clamp01((HourlyUSD - MinUSDHr)/(MaxUSDHr - MinUSDHr)).
	// 2. Otherwise use pool-relative normalization across subset candidates.
	boundsValid := norm.CostUSDHrBounds != nil &&
		isFinite(norm.CostUSDHrBounds.MinUSDHr) &&
		isFinite(norm.CostUSDHrBounds.MaxUSDHr) &&
		norm.CostUSDHrBounds.MaxUSDHr > norm.CostUSDHrBounds.MinUSDHr

	useHourlyUSD := true
	if !boundsValid {
		for _, ct := range subset {
			if ct.cand.Node.Cost.HourlyUSD == nil {
				useHourlyUSD = false
				break
			}
			v := *ct.cand.Node.Cost.HourlyUSD
			if !isFinite(v) || v <= 0 {
				useHourlyUSD = false
				break
			}
		}
	}

	rawCosts := make([]float64, len(subset))
	cMin := math.Inf(1)
	cMax := math.Inf(-1)

	if !boundsValid {
		for i, ct := range subset {
			var rc float64
			if useHourlyUSD {
				rc = *ct.cand.Node.Cost.HourlyUSD
			} else {
				rc = lookupCostTierScore(ct.cand, norm.CostTierScores)
			}
			rawCosts[i] = rc
			if rc < cMin {
				cMin = rc
			}
			if rc > cMax {
				cMax = rc
			}
		}
	}

	costSpan := cMax - cMin
	kvSpan := kvHardCap - kvSoftCap

	scored := make([]ScoredCandidate, 0, len(subset))
	for i, ct := range subset {
		sliceID := ct.cand.Slice.SliceID

		prefixMatch := 0.0
		if prefixScores != nil {
			prefixMatch = sanitizeClampFloat(prefixScores[sliceID], 0, 1, 0)
		}

		maxQRef := ct.cand.Slice.MaxQueueRef
		if maxQRef <= 0 {
			maxQRef = maxQueueDefault
		}
		baseQueue := clamp01(ct.effectiveQueue / float64(maxQRef))

		uRamp := 0.0
		if ct.hasKV && kvSpan > 0 {
			uRamp = clamp01((ct.kvUsage - kvSoftCap) / kvSpan)
		}

		qRamp := 0.0
		qForCap := math.Max(ct.scrapedWaiting, ct.effectiveQueue)
		if ct.queueSoftCap > 0 && qForCap >= float64(ct.queueSoftCap) {
			if ct.queueHardCap > ct.queueSoftCap {
				frac := clamp01((qForCap - float64(ct.queueSoftCap)) / float64(ct.queueHardCap-ct.queueSoftCap))
				qRamp = 0.5 + 0.5*frac
			} else {
				frac := clamp01((qForCap - float64(ct.queueSoftCap)) / float64(ct.queueSoftCap))
				qRamp = 0.5 + 0.5*frac
			}
		}

		pfRamp := 0.0
		projectedPrefill := float64(ct.currentPrefillTokens + ct.estPrefillTokens)
		if ct.prefillSoftCap > 0 && projectedPrefill >= float64(ct.prefillSoftCap) {
			if ct.prefillHardCap > ct.prefillSoftCap {
				frac := clamp01((projectedPrefill - float64(ct.prefillSoftCap)) / float64(ct.prefillHardCap-ct.prefillSoftCap))
				pfRamp = 0.5 + 0.5*frac
			} else {
				frac := clamp01((projectedPrefill - float64(ct.prefillSoftCap)) / float64(ct.prefillSoftCap))
				pfRamp = 0.5 + 0.5*frac
			}
		}

		normQueueDepth := math.Max(baseQueue, math.Max(uRamp, math.Max(qRamp, pfRamp)))

		normCost := 0.0
		if boundsValid {
			if ct.cand.Node.Cost.HourlyUSD != nil && isFinite(*ct.cand.Node.Cost.HourlyUSD) && *ct.cand.Node.Cost.HourlyUSD >= 0 {
				b := norm.CostUSDHrBounds
				normCost = clamp01((*ct.cand.Node.Cost.HourlyUSD - b.MinUSDHr) / (b.MaxUSDHr - b.MinUSDHr))
			} else {
				normCost = clamp01(lookupCostTierScore(ct.cand, norm.CostTierScores))
			}
		} else if isFinite(costSpan) && costSpan > costSpanEpsilon {
			normCost = clamp01((rawCosts[i] - cMin) / costSpan)
		}

		normLatency := 0.0
		if ct.observedTTFTMs > 0 {
			normLatency = math.Max(normLatency, clamp01(ct.observedTTFTMs/refTTFT))
		}
		if ct.observedTBTMs > 0 {
			normLatency = math.Max(normLatency, clamp01(ct.observedTBTMs/refTBT))
		}

		degradedPenalty := 0.0
		if ct.degraded {
			degradedPenalty = degradedSoftPenalty
		}

		score := wCache*prefixMatch - wQueue*normQueueDepth - wCost*normCost - wLatency*normLatency - degradedPenalty
		if !isFinite(score) {
			score = -1.0
		}

		scored = append(scored, ScoredCandidate{
			Candidate:      ct.cand,
			Score:          score,
			PrefixMatch:    prefixMatch,
			NormQueueDepth: normQueueDepth,
			NormCostTier:   normCost,
			NormLatency:    normLatency,
			EffectiveQueue: ct.effectiveQueue,
			KVUsage:        ct.kvUsage,
			Degraded:       ct.degraded,
			Saturated:      ct.saturated,
			HardCapped:     ct.saturated,
			RejectReason:   ct.rejectReason,
		})
	}

	slices.SortFunc(scored, compareScoredDescending)
	return scored
}

func compareScoredDescending(a, b ScoredCandidate) int {
	// Primary: higher composite Score first.
	if c := cmp.Compare(b.Score, a.Score); c != 0 {
		return c
	}
	// Secondary: lower EffectiveQueue first.
	if c := cmp.Compare(a.EffectiveQueue, b.EffectiveQueue); c != 0 {
		return c
	}
	// Tertiary: lower known KVUsage first.
	if c := compareKVPreference(a.KVUsage, b.KVUsage); c != 0 {
		return c
	}
	// Prefer non-degraded slices over slow-burn degraded slices on tie.
	if a.Degraded != b.Degraded {
		if !a.Degraded {
			return -1
		}
		return 1
	}
	// Quaternary: lower Pool.Priority number (higher operational priority) first.
	if c := cmp.Compare(a.Candidate.Pool.Priority, b.Candidate.Pool.Priority); c != 0 {
		return c
	}
	// Quinary: higher Slice.Weight first.
	if c := cmp.Compare(effectiveSliceWeight(b.Candidate.Slice), effectiveSliceWeight(a.Candidate.Slice)); c != 0 {
		return c
	}
	// Deterministic final tie-breaker.
	return cmp.Compare(a.Candidate.Slice.SliceID, b.Candidate.Slice.SliceID)
}

func effectiveSliceWeight(sl planner.SliceConfig) int {
	if sl.Weight > 0 {
		return sl.Weight
	}
	return 1
}

func sortByAlgorithm(scored []ScoredCandidate, algorithm string) {
	switch algorithm {
	case "lowest_cost_first":
		slices.SortFunc(scored, func(a, b ScoredCandidate) int {
			if c := cmp.Compare(a.NormCostTier, b.NormCostTier); c != 0 {
				return c
			}
			return compareScoredDescending(a, b)
		})
	case "strict_priority":
		slices.SortFunc(scored, func(a, b ScoredCandidate) int {
			if c := cmp.Compare(a.Candidate.Pool.Priority, b.Candidate.Pool.Priority); c != 0 {
				return c
			}
			return compareScoredDescending(a, b)
		})
	}
}

// selectFromScored picks one candidate from a sorted ScoredCandidate list using an
// algorithm-aware epsilon-tie band and Power-of-Two Choices (P2C) tie-breaking (TRAP-04).
// - composite_kv_queue_cost: band includes candidates with sMax - Score <= epsilon.
// - lowest_cost_first: band includes only candidates tying on NormCostTier (<= 1e-9) AND within epsilon on Score.
// - strict_priority: band includes only candidates sharing Pool.Priority AND within epsilon on Score.
func selectFromScored(scored []ScoredCandidate, algorithm string, epsilon float64, randIntN func(int) int) int {
	if len(scored) <= 1 {
		return 0
	}
	if !isFinite(epsilon) || epsilon < 0 {
		epsilon = defaultEpsilonBand
	}

	top := scored[0]
	bandLen := 1
	for bandLen < len(scored) {
		cand := scored[bandLen]
		inBand := false
		switch algorithm {
		case "lowest_cost_first":
			inBand = math.Abs(cand.NormCostTier-top.NormCostTier) <= costSpanEpsilon &&
				top.Score-cand.Score <= epsilon
		case "strict_priority":
			inBand = cand.Candidate.Pool.Priority == top.Candidate.Pool.Priority &&
				top.Score-cand.Score <= epsilon
		default:
			inBand = top.Score-cand.Score <= epsilon
		}
		if inBand {
			bandLen++
		} else {
			break
		}
	}

	if bandLen == 1 {
		return 0
	}
	if bandLen == 2 {
		return pickBetterPair(scored, 0, 1, algorithm, randIntN)
	}

	// Power-of-Two Choices (P2C) across near-tied band of size >= 3.
	if randIntN == nil {
		return 0
	}

	// Use weighted P2C sampling when slice weights differ inside the band; fall back
	// to uniform P2C when all weights in the band are equal.
	i, j := chooseP2CPair(scored[:bandLen], randIntN)
	return pickBetterPair(scored, i, j, algorithm, randIntN)
}

func chooseP2CPair(band []ScoredCandidate, randIntN func(int) int) (int, int) {
	n := len(band)
	firstW := effectiveSliceWeight(band[0].Candidate.Slice)
	uniform := true
	totalW := firstW
	for idx := 1; idx < n; idx++ {
		w := effectiveSliceWeight(band[idx].Candidate.Slice)
		if w != firstW {
			uniform = false
		}
		totalW += w
	}
	if uniform || totalW <= 0 {
		i := randIntN(n)
		j := randIntN(n - 1)
		if j >= i {
			j++
		}
		return i, j
	}

	pickWeighted := func(exclude int, sumW int) int {
		r := randIntN(sumW)
		acc := 0
		for idx := 0; idx < n; idx++ {
			if idx == exclude {
				continue
			}
			acc += effectiveSliceWeight(band[idx].Candidate.Slice)
			if r < acc {
				return idx
			}
		}
		for idx := n - 1; idx >= 0; idx-- {
			if idx != exclude {
				return idx
			}
		}
		return 0
	}

	i := pickWeighted(-1, totalW)
	remW := totalW - effectiveSliceWeight(band[i].Candidate.Slice)
	j := pickWeighted(i, remW)
	return i, j
}

func pickBetterPair(scored []ScoredCandidate, i, j int, algorithm string, randIntN func(int) int) int {
	a := scored[i]
	b := scored[j]

	// 0. Preserve strict algorithm ordering invariant before queue/score tie-breaking.
	switch algorithm {
	case "lowest_cost_first":
		if math.Abs(a.NormCostTier-b.NormCostTier) > costSpanEpsilon {
			if a.NormCostTier < b.NormCostTier {
				return i
			}
			return j
		}
	case "strict_priority":
		if a.Candidate.Pool.Priority != b.Candidate.Pool.Priority {
			if a.Candidate.Pool.Priority < b.Candidate.Pool.Priority {
				return i
			}
			return j
		}
	}

	// 1. Lower EffectiveQueue wins.
	if a.EffectiveQueue != b.EffectiveQueue {
		if a.EffectiveQueue < b.EffectiveQueue {
			return i
		}
		return j
	}
	// 2. Higher raw Score wins.
	if a.Score != b.Score {
		if a.Score > b.Score {
			return i
		}
		return j
	}
	// 3. Lower known KVUsage wins.
	if c := compareKVPreference(a.KVUsage, b.KVUsage); c != 0 {
		if c < 0 {
			return i
		}
		return j
	}
	// 4. Slice.Weight-biased tie-break (exact 50/50 coin flip when weights are equal).
	wa := effectiveSliceWeight(a.Candidate.Slice)
	wb := effectiveSliceWeight(b.Candidate.Slice)
	if wa == wb {
		if randIntN != nil && randIntN(2) == 1 {
			return j
		}
		return i
	}
	if randIntN == nil {
		if wb > wa {
			return j
		}
		return i
	}
	if randIntN(wa+wb) >= wa {
		return j
	}
	return i
}

func compareKVPreference(a, b float64) int {
	aKnown := a >= 0 && isFinite(a)
	bKnown := b >= 0 && isFinite(b)
	switch {
	case aKnown && bKnown:
		return cmp.Compare(a, b)
	case aKnown && !bKnown:
		return -1
	case !aKnown && bKnown:
		return 1
	default:
		return 0
	}
}

func lookupCostTierScore(cand Candidate, custom map[planner.CostTier]float64) float64 {
	tiers := [2]planner.CostTier{cand.Pool.CostTier, cand.Node.Cost.CostTier}
	for _, tier := range tiers {
		if tier == "" {
			continue
		}
		if custom != nil {
			if v, ok := custom[tier]; ok && isFinite(v) && v >= 0 {
				return v
			}
		}
		if v, ok := defaultCostTierScores[tier]; ok {
			return v
		}
	}
	return 0.50
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func clamp01(v float64) float64 {
	if !isFinite(v) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return v
}

func sanitizeNonNegFloat(v, fallback float64) float64 {
	if !isFinite(v) || v < 0 {
		return fallback
	}
	return v
}

func sanitizeClampFloat(v, lo, hi, fallback float64) float64 {
	if !isFinite(v) {
		return fallback
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
