// SPDX-License-Identifier: Apache-2.0

package router

import (
	"cmp"
	"math"
	"slices"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

const (
	defaultWCache      = 0.35
	defaultWQueue      = 0.55
	defaultWCost       = 0.10
	defaultKVSoftCap   = 0.80
	defaultKVHardCap   = 0.95
	defaultMaxQueueRef = 16
	defaultEpsilonBand = 0.02
	costSpanEpsilon    = 1e-9
	kvFallbackTieEps   = 1e-6
)

var defaultCostTierScores = map[planner.CostTier]float64{
	planner.CostSpotBurst: 0.15,
	planner.CostEconomy:   0.35,
	planner.CostWorkhorse: 0.65,
	planner.CostFlagship:  1.00,
}

type candidateTelemetry struct {
	cand           Candidate
	effectiveQueue float64
	kvUsage        float64
	hasKV          bool
	saturated      bool
}

// ScoreCandidates evaluates the composite routing score:
//
//	Score(r, n) = w_cache*PrefixMatch(r, n) - w_queue*NormQueueDepth(n) - w_cost*NormCostTier(n)
//
// with delta-reconciled EffectiveQueue, KV soft ramp + hard-cap admission gating,
// pool-relative NormCostTier, and strict NaN/±Inf immunity (TRAP-04, TRAP-11).
func ScoreCandidates(
	candidates []Candidate,
	prefixScores map[string]float64,
	metrics telemetry.MetricsStore,
	weights planner.ScoreWeights,
	norm planner.NormalizationConfig,
	now time.Time,
) []ScoredCandidate {
	if len(candidates) == 0 {
		return nil
	}

	wCache := sanitizeNonNegFloat(weights.WCache, 0)
	wQueue := sanitizeNonNegFloat(weights.WQueue, 0)
	wCost := sanitizeNonNegFloat(weights.WCost, 0)
	if wCache == 0 && wQueue == 0 && wCost == 0 {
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

	maxQueueDefault := norm.MaxQueueRef
	if maxQueueDefault <= 0 {
		maxQueueDefault = defaultMaxQueueRef
	}

	allTelemetry := make([]candidateTelemetry, 0, len(candidates))
	eligible := make([]candidateTelemetry, 0, len(candidates))

	for _, cand := range candidates {
		sliceID := cand.Slice.SliceID

		var localInFlight float64
		var snap telemetry.SliceMetricsSnapshot
		var hasSnap bool
		var fresh bool

		if metrics != nil {
			li := metrics.LocalInFlight(sliceID)
			if li > 0 {
				localInFlight = float64(li)
			}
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
		if fresh {
			scrapedRunning := sanitizeNonNegFloat(snap.ScrapedRunning, 0)
			scrapedWaiting := sanitizeNonNegFloat(snap.ScrapedWaiting, 0)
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

		saturated := hasKV && kvUsage >= kvHardCap
		ct := candidateTelemetry{
			cand:           cand,
			effectiveQueue: effectiveQueue,
			kvUsage:        kvUsage,
			hasKV:          hasKV,
			saturated:      saturated,
		}
		allTelemetry = append(allTelemetry, ct)
		if !saturated {
			eligible = append(eligible, ct)
		}
	}

	// KV hard-cap saturation fallback: fail fast if configured, otherwise degrade
	// gracefully to the least-saturated subset.
	if len(eligible) == 0 {
		if norm.FailFastOnAllSaturated {
			return nil
		}
		minKV := allTelemetry[0].kvUsage
		for i := 1; i < len(allTelemetry); i++ {
			if allTelemetry[i].kvUsage < minKV {
				minKV = allTelemetry[i].kvUsage
			}
		}
		for _, ct := range allTelemetry {
			if ct.kvUsage <= minKV+kvFallbackTieEps {
				eligible = append(eligible, ct)
			}
		}
	}

	// Cost normalization:
	// 1. When CostUSDHrBounds (MaxUSDHr > MinUSDHr) is configured and a node specifies
	//    HourlyUSD, normalize directly via clamp01((HourlyUSD - MinUSDHr)/(MaxUSDHr - MinUSDHr)).
	// 2. Otherwise use pool-relative normalization across eligible candidates.
	boundsValid := norm.CostUSDHrBounds != nil &&
		isFinite(norm.CostUSDHrBounds.MinUSDHr) &&
		isFinite(norm.CostUSDHrBounds.MaxUSDHr) &&
		norm.CostUSDHrBounds.MaxUSDHr > norm.CostUSDHrBounds.MinUSDHr

	useHourlyUSD := true
	if !boundsValid {
		for _, ct := range eligible {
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

	rawCosts := make([]float64, len(eligible))
	cMin := math.Inf(1)
	cMax := math.Inf(-1)

	if !boundsValid {
		for i, ct := range eligible {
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

	scored := make([]ScoredCandidate, 0, len(eligible))
	for i, ct := range eligible {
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
		normQueueDepth := math.Max(baseQueue, uRamp)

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

		score := wCache*prefixMatch - wQueue*normQueueDepth - wCost*normCost
		if !isFinite(score) {
			score = -1.0
		}

		scored = append(scored, ScoredCandidate{
			Candidate:      ct.cand,
			Score:          score,
			PrefixMatch:    prefixMatch,
			NormQueueDepth: normQueueDepth,
			NormCostTier:   normCost,
			EffectiveQueue: ct.effectiveQueue,
			KVUsage:        ct.kvUsage,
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
