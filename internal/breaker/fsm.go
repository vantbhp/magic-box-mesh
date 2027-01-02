// SPDX-License-Identifier: Apache-2.0

package breaker

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	defaultConsecutiveStalls  = 3
	defaultConsecutive5xx     = 3
	defaultWindowSec          = 30
	defaultMinWindowSamples   = 5
	defaultZombieRateThresh   = 0.50
	defaultOpenCooldown       = 15 * time.Second
	defaultMaxCooldown        = 60 * time.Second
	defaultHalfOpenMaxProbes  = 1
	defaultProbeEndpointPath  = "/v1/chat/completions"
	defaultProbePrompt        = "ping"
	defaultProbeMaxTokens     = 4
	defaultProbeTimeout       = 5 * time.Second
	defaultSuccessThreshold   = 2
	defaultSlowBurnMinSamples = 5
	slowBurnEWMAAlpha         = 0.25
	slowBurnBaselineAlpha     = 0.02
	slowBurnBaselineDownAlpha = 0.05
	fastReprobeLead           = 1 * time.Second
	fastReprobeAntiFlapFloor  = 5 * time.Second
	minProbeInterval          = 50 * time.Millisecond
	maxProbeInterval          = 500 * time.Millisecond
	minProbeLeaseTTL          = 1 * time.Second
	maxProbeRespBytes         = 64 * 1024
)

var _ BreakerController = (*FSMManager)(nil)

func noopRelease() {}

func blockRedirects(*http.Request, []*http.Request) error {
	return http.ErrUseLastResponse
}

type windowBucket struct {
	sec      int64
	valid    bool
	zombies  int
	outcomes int
}

type sliceBreaker struct {
	sliceID                   string
	state                     State
	degraded                  bool
	sleeping                  bool
	ewmaTTFTMs                float64
	baselineTTFTMs            float64
	slowBurnSamples           int
	consecutiveZombies        int
	consecutive5xx            int
	tripCount                 int // Monotonic cumulative trips (never reset for Prometheus counter contract)
	consecutiveTrips          int // Backoff counter (reset on CLOSED recovery or Reset)
	halfOpenSuccesses         int
	consecutiveHealthyScrapes int
	consecutiveFailedScrapes  int
	lastHalfOpenFailureAt     time.Time
	lastTelemetrySeq          uint64
	lastTripReason            string
	lastTransitionAt          time.Time
	openUntil                 time.Time
	buckets                   []windowBucket
	activeLeases              map[uint64]time.Time
	lastTelemetry             TelemetrySample
	hasTelemetry              bool
}

func (s *sliceBreaker) pruneExpiredLeases(now time.Time) {
	for id, exp := range s.activeLeases {
		if !now.Before(exp) {
			delete(s.activeLeases, id)
		}
	}
}

func (s *sliceBreaker) recordWindow(ts time.Time, zombie bool) {
	n := int64(len(s.buckets))
	if n == 0 {
		return
	}
	sec := ts.Unix()
	idx := sec % n
	if idx < 0 {
		idx += n
	}
	b := &s.buckets[idx]
	if !b.valid || b.sec != sec {
		*b = windowBucket{sec: sec, valid: true}
	}
	b.outcomes++
	if zombie {
		b.zombies++
	}
}

func (s *sliceBreaker) windowTotals(now time.Time) (zombies, outcomes int) {
	n := int64(len(s.buckets))
	if n == 0 {
		return 0, 0
	}
	nowSec := now.Unix()
	cutoff := nowSec - n + 1
	for i := range s.buckets {
		b := &s.buckets[i]
		if !b.valid || b.sec < cutoff {
			continue
		}
		zombies += b.zombies
		outcomes += b.outcomes
	}
	return zombies, outcomes
}

func (s *sliceBreaker) clearWindow() {
	for i := range s.buckets {
		s.buckets[i] = windowBucket{}
	}
}

// FSMManager manages per-slice Zombie-GPU circuit breaker finite state machines.
type FSMManager struct {
	enabled                 bool
	consecutiveStallsToTrip int
	consecutive5xxToTrip    int
	windowSec               int
	minWindowSamples        int
	zombieRateThreshold     float64
	windowZombieCountToTrip int
	slowBurnTTFTRatio       float64
	slowBurnTTFTMs          float64
	slowBurnMinSamples      int
	slowBurnTripOnDegraded  bool
	openCooldown            time.Duration
	maxCooldown             time.Duration
	halfOpenMaxProbes       int
	activeProbeEnabled      bool
	probeEndpointPath       string
	probePrompt             string
	probeMaxTokens          int
	probeTimeout            time.Duration
	successThreshold        int
	probeInterval           time.Duration
	probeLeaseTTL           time.Duration
	ejectScope              string

	now           func() time.Time
	httpClient    *http.Client
	ownsTransport bool
	probeTargets  map[string]ProbeTarget
	topology      map[string]SliceTopology

	mu          sync.Mutex
	slices      map[string]*sliceBreaker
	nextLeaseID uint64
	onTrip      func(sliceID string, reason string)

	activeProberRunning atomic.Bool
	lifecycleMu         sync.Mutex
	started             bool
	closed              bool
	cancel              context.CancelFunc
	wg                  sync.WaitGroup
	closeOnce           sync.Once
}

// NewManager creates an FSMManager initialized for sliceIDs with normalized defaults.
func NewManager(cfg planner.CircuitBreakerConfig, sliceIDs []string, opts ...Option) *FSMManager {
	enabled := true
	if cfg.Enabled != nil {
		enabled = *cfg.Enabled
	}

	ttftTimeout := time.Duration(cfg.TTFTTimeoutMs) * time.Millisecond
	if ttftTimeout <= 0 {
		ttftTimeout = defaultWatchdogTTFT
	}
	tbtTimeout := time.Duration(cfg.MaxTBTStallMs) * time.Millisecond
	if tbtTimeout <= 0 {
		tbtTimeout = defaultWatchdogTBT
	}

	consecutiveStalls := cfg.ConsecutiveStallsToTrip
	if consecutiveStalls <= 0 {
		consecutiveStalls = defaultConsecutiveStalls
	}
	consecutive5xx := cfg.Consecutive5xxToTrip
	if consecutive5xx <= 0 {
		consecutive5xx = defaultConsecutive5xx
	}
	windowSec := cfg.WindowSec
	if windowSec <= 0 {
		windowSec = defaultWindowSec
	}
	minWindowSamples := cfg.MinWindowSamples
	if minWindowSamples <= 0 {
		minWindowSamples = defaultMinWindowSamples
	}
	zombieRate := cfg.ZombieRateThreshold
	if zombieRate <= 0 {
		zombieRate = defaultZombieRateThresh
	} else if zombieRate > 1.0 {
		zombieRate = 1.0
	}
	windowZombieCount := cfg.WindowZombieCountToTrip
	if windowZombieCount < 0 {
		windowZombieCount = 0
	}
	slowBurnRatio := cfg.SlowBurnTTFTRatio
	if math.IsNaN(slowBurnRatio) || math.IsInf(slowBurnRatio, 0) || slowBurnRatio < 1.0 {
		slowBurnRatio = 0
	}
	slowBurnMs := cfg.SlowBurnTTFTMs
	if math.IsNaN(slowBurnMs) || math.IsInf(slowBurnMs, 0) || slowBurnMs <= 0 {
		slowBurnMs = 0
	}
	slowBurnMin := cfg.SlowBurnMinSamples
	if slowBurnMin <= 0 {
		slowBurnMin = defaultSlowBurnMinSamples
	}

	openCooldown := time.Duration(cfg.OpenCooldownMs) * time.Millisecond
	if openCooldown <= 0 {
		openCooldown = defaultOpenCooldown
	}
	maxCooldown := time.Duration(cfg.MaxCooldownMs) * time.Millisecond
	if maxCooldown <= 0 {
		maxCooldown = defaultMaxCooldown
	}
	if maxCooldown < openCooldown {
		maxCooldown = openCooldown
	}

	halfOpenMax := cfg.HalfOpenMaxProbes
	if halfOpenMax <= 0 {
		halfOpenMax = defaultHalfOpenMaxProbes
	}

	activeProbeEnabled := true
	if cfg.HalfOpenProbe.Enabled != nil {
		activeProbeEnabled = *cfg.HalfOpenProbe.Enabled
	}
	probePath := cfg.HalfOpenProbe.EndpointPath
	if probePath == "" {
		probePath = defaultProbeEndpointPath
	}
	probePrompt := cfg.HalfOpenProbe.Prompt
	if probePrompt == "" {
		probePrompt = defaultProbePrompt
	}
	probeMaxTokens := cfg.HalfOpenProbe.MaxTokens
	if probeMaxTokens <= 0 {
		probeMaxTokens = defaultProbeMaxTokens
	}
	probeTimeout := time.Duration(cfg.HalfOpenProbe.ProbeTimeoutMs) * time.Millisecond
	if probeTimeout <= 0 {
		probeTimeout = defaultProbeTimeout
	}
	successThreshold := cfg.HalfOpenProbe.SuccessThreshold
	if successThreshold <= 0 {
		successThreshold = defaultSuccessThreshold
	}

	probeInterval := openCooldown / 2
	if probeInterval < minProbeInterval {
		probeInterval = minProbeInterval
	}
	if probeInterval > maxProbeInterval {
		probeInterval = maxProbeInterval
	}

	probeLeaseTTL := ttftTimeout + tbtTimeout
	if doubleProbe := 2 * probeTimeout; doubleProbe > probeLeaseTTL {
		probeLeaseTTL = doubleProbe
	}
	if probeLeaseTTL < minProbeLeaseTTL {
		probeLeaseTTL = minProbeLeaseTTL
	}

	ejectScope := strings.ToLower(strings.TrimSpace(cfg.EjectScope))
	if ejectScope != "gpu" && ejectScope != "node" {
		ejectScope = "slice"
	}

	m := &FSMManager{
		enabled:                 enabled,
		consecutiveStallsToTrip: consecutiveStalls,
		consecutive5xxToTrip:    consecutive5xx,
		windowSec:               windowSec,
		minWindowSamples:        minWindowSamples,
		zombieRateThreshold:     zombieRate,
		windowZombieCountToTrip: windowZombieCount,
		slowBurnTTFTRatio:       slowBurnRatio,
		slowBurnTTFTMs:          slowBurnMs,
		slowBurnMinSamples:      slowBurnMin,
		slowBurnTripOnDegraded:  cfg.SlowBurnTripOnDegraded,
		openCooldown:            openCooldown,
		maxCooldown:             maxCooldown,
		halfOpenMaxProbes:       halfOpenMax,
		activeProbeEnabled:      activeProbeEnabled,
		probeEndpointPath:       probePath,
		probePrompt:             probePrompt,
		probeMaxTokens:          probeMaxTokens,
		probeTimeout:            probeTimeout,
		successThreshold:        successThreshold,
		probeInterval:           probeInterval,
		probeLeaseTTL:           probeLeaseTTL,
		ejectScope:              ejectScope,
		now:                     time.Now,
		slices:                  make(map[string]*sliceBreaker, len(sliceIDs)),
	}

	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}

	if m.httpClient == nil {
		tr := &http.Transport{
			Proxy:                 nil,
			DisableCompression:    true,
			MaxIdleConns:          32,
			MaxIdleConnsPerHost:   4,
			IdleConnTimeout:       30 * time.Second,
			ResponseHeaderTimeout: m.probeTimeout,
		}
		m.httpClient = &http.Client{
			Transport:     tr,
			CheckRedirect: blockRedirects,
		}
		m.ownsTransport = true
	}

	initNow := m.now()
	for _, id := range sliceIDs {
		if id == "" {
			continue
		}
		if _, exists := m.slices[id]; exists {
			continue
		}
		m.slices[id] = &sliceBreaker{
			sliceID:          id,
			state:            StateClosed,
			lastTransitionAt: initNow,
			buckets:          make([]windowBucket, m.windowSec),
			activeLeases:     make(map[uint64]time.Time, m.halfOpenMaxProbes),
		}
	}

	return m
}

func (m *FSMManager) isActiveProbeSlice(sliceID string) bool {
	if !m.activeProbeEnabled || !m.activeProberRunning.Load() {
		return false
	}
	_, ok := m.probeTargets[sliceID]
	return ok
}

// Allow checks whether sliceID may admit a request. For HALF_OPEN passive probes,
// at most HalfOpenMaxProbes concurrent requests are admitted and release is guaranteed
// idempotent via sync.Once (plus a monotonic lease TTL safety net).
func (m *FSMManager) Allow(sliceID string) (bool, func()) {
	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return false, noopRelease
	}

	now := m.now()
	s.pruneExpiredLeases(now)

	if !m.enabled {
		if s.state == StateDraining || s.state == StateOpen {
			m.mu.Unlock()
			return false, noopRelease
		}
		m.mu.Unlock()
		return true, noopRelease
	}

	switch s.state {
	case StateClosed:
		m.mu.Unlock()
		return true, noopRelease
	case StateDraining:
		m.mu.Unlock()
		return false, noopRelease
	case StateOpen:
		if now.Before(s.openUntil) {
			m.mu.Unlock()
			return false, noopRelease
		}
		if m.isActiveProbeSlice(sliceID) {
			m.mu.Unlock()
			return false, noopRelease
		}
		s.state = StateHalfOpen
		s.lastTransitionAt = now
		s.halfOpenSuccesses = 0
		clear(s.activeLeases)
		return m.admitHalfOpenLocked(s, now)
	case StateHalfOpen:
		if m.isActiveProbeSlice(sliceID) {
			m.mu.Unlock()
			return false, noopRelease
		}
		return m.admitHalfOpenLocked(s, now)
	default:
		m.mu.Unlock()
		return false, noopRelease
	}
}

func (m *FSMManager) admitHalfOpenLocked(s *sliceBreaker, now time.Time) (bool, func()) {
	if len(s.activeLeases) >= m.halfOpenMaxProbes {
		m.mu.Unlock()
		return false, noopRelease
	}
	m.nextLeaseID++
	leaseID := m.nextLeaseID
	s.activeLeases[leaseID] = now.Add(m.probeLeaseTTL)
	sliceID := s.sliceID
	m.mu.Unlock()
	return true, m.makeReleaseFunc(sliceID, leaseID)
}

func (m *FSMManager) makeReleaseFunc(sliceID string, leaseID uint64) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			m.mu.Lock()
			if s, ok := m.slices[sliceID]; ok {
				delete(s.activeLeases, leaseID)
			}
			m.mu.Unlock()
		})
	}
}

// RecordOutcome updates circuit breaker counters and state transitions for sliceID.
// OutcomeClientCanceled incurs zero penalty and never trips or re-opens a slice.
func (m *FSMManager) RecordOutcome(sliceID string, outcome RequestOutcome) {
	if !m.enabled || outcome.Kind == OutcomeClientCanceled {
		return
	}

	type tripNotification struct {
		sliceID string
		reason  string
	}
	var (
		trips    []tripNotification
		onTripFn func(string, string)
	)

	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return
	}

	now := outcome.ObservedAt
	if now.IsZero() {
		now = m.now()
	}
	s.pruneExpiredLeases(now)

	recordTrips := func(reason string) {
		tripped := m.tripOpenWithScopeLocked(s, now, reason)
		for _, tr := range tripped {
			trips = append(trips, tripNotification(tr))
		}
		onTripFn = m.onTrip
	}

	switch outcome.Kind {
	case OutcomeSuccess:
		switch s.state {
		case StateClosed:
			s.consecutiveZombies = 0
			s.consecutive5xx = 0
			s.recordWindow(now, false)
			if m.updateSlowBurnLocked(s, outcome.TTFTMs) && m.slowBurnTripOnDegraded {
				recordTrips("slow_burn_ttft_degraded")
			}
		case StateHalfOpen:
			s.consecutiveZombies = 0
			s.consecutive5xx = 0
			s.halfOpenSuccesses++
			if s.halfOpenSuccesses >= m.successThreshold {
				s.state = StateClosed
				s.degraded = false
				s.ewmaTTFTMs = 0
				s.baselineTTFTMs = 0
				s.slowBurnSamples = 0
				s.consecutiveTrips = 0
				s.halfOpenSuccesses = 0
				s.consecutiveHealthyScrapes = 0
				s.consecutiveFailedScrapes = 0
				s.lastHalfOpenFailureAt = time.Time{}
				s.lastTripReason = ""
				s.openUntil = time.Time{}
				s.lastTransitionAt = now
				s.clearWindow()
				clear(s.activeLeases)
			}
		case StateOpen, StateDraining:
			// Preserve explicit OPEN/DRAINING state until cooldown or Reset.
		}

	case OutcomeTTFTZombie, OutcomeTBTZombie:
		switch s.state {
		case StateClosed:
			s.consecutiveZombies++
			s.recordWindow(now, true)
			winZombies, winOutcomes := s.windowTotals(now)
			switch {
			case s.consecutiveZombies >= m.consecutiveStallsToTrip:
				recordTrips(fmt.Sprintf("consecutive_%s:%d", outcome.Kind, s.consecutiveZombies))
			case m.windowZombieCountToTrip > 0 && winZombies >= m.windowZombieCountToTrip:
				recordTrips(fmt.Sprintf("window_tbt_zombie:%d", winZombies))
			case winOutcomes >= m.minWindowSamples && float64(winZombies)/float64(winOutcomes) >= m.zombieRateThreshold:
				recordTrips(fmt.Sprintf("window_zombie_rate:%d/%d", winZombies, winOutcomes))
			}
		case StateHalfOpen:
			s.lastHalfOpenFailureAt = now
			recordTrips(fmt.Sprintf("half_open_%s", outcome.Kind))
		case StateOpen, StateDraining:
			// Already isolated.
		}

	case OutcomeHTTP5xx, OutcomeTransportError:
		switch s.state {
		case StateClosed:
			s.consecutive5xx++
			if s.consecutive5xx >= m.consecutive5xxToTrip {
				recordTrips(fmt.Sprintf("consecutive_%s:%d", outcome.Kind, s.consecutive5xx))
			}
		case StateHalfOpen:
			s.lastHalfOpenFailureAt = now
			recordTrips(fmt.Sprintf("half_open_%s", outcome.Kind))
		case StateOpen, StateDraining:
			// Already isolated.
		}
	}

	m.mu.Unlock()

	if onTripFn != nil {
		for _, tr := range trips {
			onTripFn(tr.sliceID, tr.reason)
		}
	}
}

type scopeTrip struct {
	sliceID string
	reason  string
}

func (m *FSMManager) updateSlowBurnLocked(s *sliceBreaker, ttftMs float64) bool {
	if ttftMs <= 0 || math.IsNaN(ttftMs) || math.IsInf(ttftMs, 0) {
		return false
	}

	s.slowBurnSamples++
	if s.slowBurnSamples == 1 || s.ewmaTTFTMs <= 0 {
		s.ewmaTTFTMs = ttftMs
		s.baselineTTFTMs = ttftMs
	} else {
		s.ewmaTTFTMs = slowBurnEWMAAlpha*ttftMs + (1.0-slowBurnEWMAAlpha)*s.ewmaTTFTMs
		if s.slowBurnSamples <= m.slowBurnMinSamples {
			s.baselineTTFTMs = ((s.baselineTTFTMs * float64(s.slowBurnSamples-1)) + ttftMs) / float64(s.slowBurnSamples)
		} else if !s.degraded {
			if ttftMs < s.baselineTTFTMs {
				s.baselineTTFTMs = slowBurnBaselineDownAlpha*ttftMs + (1.0-slowBurnBaselineDownAlpha)*s.baselineTTFTMs
			} else if ttftMs <= s.baselineTTFTMs*1.5 {
				s.baselineTTFTMs = slowBurnBaselineAlpha*ttftMs + (1.0-slowBurnBaselineAlpha)*s.baselineTTFTMs
			}
		}
	}

	if m.slowBurnTTFTMs <= 0 && m.slowBurnTTFTRatio <= 0 {
		s.degraded = false
		return false
	}
	if s.slowBurnSamples < m.slowBurnMinSamples {
		return false
	}

	breached := (m.slowBurnTTFTMs > 0 && s.ewmaTTFTMs >= m.slowBurnTTFTMs) ||
		(m.slowBurnTTFTRatio > 0 && s.baselineTTFTMs > 0 && (s.ewmaTTFTMs/s.baselineTTFTMs) >= m.slowBurnTTFTRatio)
	s.degraded = breached
	return breached
}

func (m *FSMManager) tripOpenLocked(s *sliceBreaker, now time.Time, reason string) {
	s.tripCount++
	s.consecutiveTrips++
	cooldown := m.computeCooldown(s.consecutiveTrips)
	s.state = StateOpen
	s.openUntil = now.Add(cooldown)
	s.lastTransitionAt = now
	s.lastTripReason = reason
	s.halfOpenSuccesses = 0
	s.consecutiveHealthyScrapes = 0
	s.consecutiveFailedScrapes = 0
	clear(s.activeLeases)
}

func (m *FSMManager) tripOpenWithScopeLocked(s *sliceBreaker, now time.Time, reason string) []scopeTrip {
	m.tripOpenLocked(s, now, reason)
	out := []scopeTrip{{sliceID: s.sliceID, reason: reason}}

	if m.ejectScope != "gpu" && m.ejectScope != "node" {
		return out
	}
	srcTopo, ok := m.topology[s.sliceID]
	if !ok || srcTopo.NodeID == "" {
		return out
	}

	// Deterministic sibling traversal by slice_id.
	siblingIDs := make([]string, 0, len(m.slices))
	for id := range m.slices {
		if id != s.sliceID {
			siblingIDs = append(siblingIDs, id)
		}
	}
	slices.Sort(siblingIDs)

	for _, sibID := range siblingIDs {
		sib := m.slices[sibID]
		if sib.state == StateOpen || sib.state == StateDraining {
			continue
		}
		sibTopo, hasTopo := m.topology[sibID]
		if !hasTopo || sibTopo.NodeID != srcTopo.NodeID {
			continue
		}
		shouldCascade := false
		if m.ejectScope == "node" {
			shouldCascade = true
		} else if m.ejectScope == "gpu" && sharesAnyGPU(srcTopo.GPUIndices, sibTopo.GPUIndices) {
			shouldCascade = true
		}
		if !shouldCascade {
			continue
		}
		sibReason := fmt.Sprintf("%s_eject_cascade:%s:%s", m.ejectScope, s.sliceID, reason)
		m.tripOpenLocked(sib, now, sibReason)
		out = append(out, scopeTrip{sliceID: sibID, reason: sibReason})
	}
	return out
}

func sharesAnyGPU(a, b []int) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	for _, x := range a {
		if slices.Contains(b, x) {
			return true
		}
	}
	return false
}

func (m *FSMManager) computeCooldown(tripCount int) time.Duration {
	cooldown := m.openCooldown
	for i := 1; i < tripCount && cooldown < m.maxCooldown; i++ {
		if cooldown > m.maxCooldown/2 {
			cooldown = m.maxCooldown
			break
		}
		cooldown *= 2
	}
	if cooldown > m.maxCooldown {
		cooldown = m.maxCooldown
	}
	return cooldown
}

// ObserveTelemetry records out-of-band telemetry metadata for sliceID, applies
// health-assisted fast re-probe on consecutive healthy scrapes while OPEN, and
// accelerates SIGSTOP/freeze detection when consecutive scrape failures coincide
// with active in-flight requests or recent stream stalls.
func (m *FSMManager) ObserveTelemetry(sliceID string, sample TelemetrySample) {
	var (
		trips    []scopeTrip
		onTripFn func(string, string)
	)

	m.mu.Lock()
	if s, ok := m.slices[sliceID]; ok {
		if sample.ScrapeSeq > 0 && sample.ScrapeSeq <= s.lastTelemetrySeq {
			m.mu.Unlock()
			return
		}
		if sample.ScrapeSeq > 0 {
			s.lastTelemetrySeq = sample.ScrapeSeq
		}
		now := m.now()
		if sample.ObservedAt.IsZero() {
			sample.ObservedAt = now
		}
		s.lastTelemetry = sample
		s.hasTelemetry = true

		if !s.sleeping {
			trips = m.applyScrapeHealthLocked(s, now, sample.ScrapeOK, sample.ActiveInFlight)
			if len(trips) > 0 {
				onTripFn = m.onTrip
			}
		}
	}
	m.mu.Unlock()

	if onTripFn != nil {
		for _, tr := range trips {
			onTripFn(tr.sliceID, tr.reason)
		}
	}
}

// NotifyScrapeHealth feeds a health/telemetry scrape outcome directly into the FSM:
//   - While OPEN, >= 2 consecutive healthy scrapes pull openUntil forward to now+1s
//     (respecting a 5s anti-flap floor since the most recent HALF_OPEN probe failure),
//     preserving OPEN -> HALF_OPEN single-flight synthetic probing with zero thundering herd.
//   - While CLOSED, >= 2 consecutive unhealthy scrapes combined with a recent stream stall
//     accelerate tripping CLOSED -> OPEN (scrape_and_stream_stall).
func (m *FSMManager) NotifyScrapeHealth(sliceID string, healthy bool) {
	var (
		trips    []scopeTrip
		onTripFn func(string, string)
	)

	m.mu.Lock()
	if s, ok := m.slices[sliceID]; ok && !s.sleeping {
		now := m.now()
		trips = m.applyScrapeHealthLocked(s, now, healthy, 0)
		if len(trips) > 0 {
			onTripFn = m.onTrip
		}
	}
	m.mu.Unlock()

	if onTripFn != nil {
		for _, tr := range trips {
			onTripFn(tr.sliceID, tr.reason)
		}
	}
}

func (m *FSMManager) applyScrapeHealthLocked(
	s *sliceBreaker,
	now time.Time,
	healthy bool,
	activeInFlight int64,
) []scopeTrip {
	if healthy {
		s.consecutiveFailedScrapes = 0
		if s.state == StateOpen {
			s.consecutiveHealthyScrapes++
			if s.consecutiveHealthyScrapes >= 2 {
				target := now.Add(fastReprobeLead)
				if !s.lastHalfOpenFailureAt.IsZero() {
					floor := s.lastHalfOpenFailureAt.Add(fastReprobeAntiFlapFloor)
					if target.Before(floor) {
						target = floor
					}
				}
				if target.Before(s.openUntil) {
					s.openUntil = target
				}
			}
		} else {
			s.consecutiveHealthyScrapes = 0
		}
		return nil
	}

	s.consecutiveHealthyScrapes = 0
	s.consecutiveFailedScrapes++
	if m.enabled && s.state == StateClosed && s.consecutiveFailedScrapes >= 2 {
		winZombies, _ := s.windowTotals(now)
		if activeInFlight > 0 || winZombies >= 1 {
			return m.tripOpenWithScopeLocked(s, now, "scrape_and_stream_stall")
		}
	}
	return nil
}

// SetSliceSleeping suppresses scrape-failure and scrape-stall false trips while a
// slice is intentionally parked in SLEEPING_L1, SLEEPING_L2, or COLD residency state.
func (m *FSMManager) SetSliceSleeping(sliceID string, sleeping bool) {
	m.mu.Lock()
	if s, ok := m.slices[sliceID]; ok {
		s.sleeping = sleeping
		s.consecutiveFailedScrapes = 0
		s.consecutiveHealthyScrapes = 0
	}
	m.mu.Unlock()
}

// LastTelemetry returns the most recent telemetry sample observed for sliceID.
func (m *FSMManager) LastTelemetry(sliceID string) (TelemetrySample, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	s, ok := m.slices[sliceID]
	if !ok || !s.hasTelemetry {
		return TelemetrySample{}, false
	}
	return s.lastTelemetry, true
}

// ProbeTargetsFromPools builds a ProbeTarget map from configured pools and slices.
func ProbeTargetsFromPools(pools []planner.PoolConfig) map[string]ProbeTarget {
	return buildProbeTargets(pools, nil)
}

// ProbeTargetsFromConfig builds a ProbeTarget map enriched with each model's declared
// api_protocols so embedding-only and Anthropic-only slices probe their native endpoints.
func ProbeTargetsFromConfig(cfg *planner.MeshConfig) map[string]ProbeTarget {
	if cfg == nil {
		return nil
	}
	modelProtocols := make(map[string][]string, len(cfg.Models))
	for _, mod := range cfg.Models {
		if len(mod.APIProtocols) > 0 {
			cp := make([]string, len(mod.APIProtocols))
			copy(cp, mod.APIProtocols)
			modelProtocols[mod.ModelID] = cp
		}
	}
	return buildProbeTargets(cfg.Pools, modelProtocols)
}

func buildProbeTargets(pools []planner.PoolConfig, modelProtocols map[string][]string) map[string]ProbeTarget {
	targets := make(map[string]ProbeTarget)
	for i := range pools {
		pool := &pools[i]
		modelID := pool.UpstreamModelID
		if modelID == "" {
			modelID = pool.ModelID
		}
		var protos []string
		if modelProtocols != nil && len(modelProtocols[pool.ModelID]) > 0 {
			protos = make([]string, len(modelProtocols[pool.ModelID]))
			copy(protos, modelProtocols[pool.ModelID])
		}
		for j := range pool.Slices {
			sl := &pool.Slices[j]
			if sl.SliceID == "" || sl.Endpoint == "" {
				continue
			}
			targets[sl.SliceID] = ProbeTarget{
				SliceID:         sl.SliceID,
				Endpoint:        sl.Endpoint,
				UpstreamModelID: modelID,
				APIKeyEnv:       sl.APIKeyEnv,
				APIProtocols:    protos,
			}
		}
	}
	return targets
}

// SliceTopologyFromPools extracts node and GPU index membership per slice for eject_scope cascades.
func SliceTopologyFromPools(pools []planner.PoolConfig) map[string]SliceTopology {
	topo := make(map[string]SliceTopology)
	for i := range pools {
		for j := range pools[i].Slices {
			sl := &pools[i].Slices[j]
			if sl.SliceID == "" {
				continue
			}
			var gpus []int
			if len(sl.HardwareSlice.GPUIndices) > 0 {
				gpus = make([]int, len(sl.HardwareSlice.GPUIndices))
				copy(gpus, sl.HardwareSlice.GPUIndices)
			}
			topo[sl.SliceID] = SliceTopology{
				SliceID:    sl.SliceID,
				NodeID:     sl.NodeID,
				GPUIndices: gpus,
			}
		}
	}
	return topo
}

// SyncSlices registers newly added slices and refreshes probe/topology metadata during
// hot-reload while preserving existing slice breaker states and monotonic trip counters.
func (m *FSMManager) SyncSlices(
	cfg planner.CircuitBreakerConfig,
	sliceIDs []string,
	targets map[string]ProbeTarget,
	topo map[string]SliceTopology,
) {
	m.mu.Lock()
	defer m.mu.Unlock()

	now := m.now()
	if scope := strings.ToLower(strings.TrimSpace(cfg.EjectScope)); scope == "slice" || scope == "gpu" || scope == "node" {
		m.ejectScope = scope
	}
	if cfg.WindowZombieCountToTrip >= 0 {
		m.windowZombieCountToTrip = cfg.WindowZombieCountToTrip
	}
	if !math.IsNaN(cfg.SlowBurnTTFTRatio) && !math.IsInf(cfg.SlowBurnTTFTRatio, 0) {
		if cfg.SlowBurnTTFTRatio >= 1.0 {
			m.slowBurnTTFTRatio = cfg.SlowBurnTTFTRatio
		} else {
			m.slowBurnTTFTRatio = 0
		}
	}
	if !math.IsNaN(cfg.SlowBurnTTFTMs) && !math.IsInf(cfg.SlowBurnTTFTMs, 0) && cfg.SlowBurnTTFTMs >= 0 {
		m.slowBurnTTFTMs = cfg.SlowBurnTTFTMs
	}
	if cfg.SlowBurnMinSamples > 0 {
		m.slowBurnMinSamples = cfg.SlowBurnMinSamples
	}
	m.slowBurnTripOnDegraded = cfg.SlowBurnTripOnDegraded
	if cfg.OpenCooldownMs > 0 {
		m.openCooldown = time.Duration(cfg.OpenCooldownMs) * time.Millisecond
	}
	if cfg.MaxCooldownMs > 0 {
		mc := time.Duration(cfg.MaxCooldownMs) * time.Millisecond
		if mc < m.openCooldown {
			mc = m.openCooldown
		}
		m.maxCooldown = mc
	}
	for _, id := range sliceIDs {
		if id == "" {
			continue
		}
		if _, exists := m.slices[id]; !exists {
			m.slices[id] = &sliceBreaker{
				sliceID:          id,
				state:            StateClosed,
				lastTransitionAt: now,
				buckets:          make([]windowBucket, m.windowSec),
				activeLeases:     make(map[uint64]time.Time, m.halfOpenMaxProbes),
			}
		}
	}
	if len(targets) > 0 {
		if m.probeTargets == nil {
			m.probeTargets = make(map[string]ProbeTarget, len(targets))
		}
		for id, t := range targets {
			m.probeTargets[id] = t
		}
	}
	if len(topo) > 0 {
		if m.topology == nil {
			m.topology = make(map[string]SliceTopology, len(topo))
		}
		for id, entry := range topo {
			m.topology[id] = entry
		}
	}
}

// SetOnTrip registers a callback invoked outside the manager mutex whenever a slice
// transitions into StateOpen.
func (m *FSMManager) SetOnTrip(fn func(sliceID string, reason string)) {
	m.mu.Lock()
	m.onTrip = fn
	m.mu.Unlock()
}

// ForceOpen administratively opens sliceID with exponential cooldown and invokes onTrip.
func (m *FSMManager) ForceOpen(sliceID string, reason string) error {
	if reason == "" {
		reason = "operator_force_open"
	}

	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return fmt.Errorf("%w: %s", ErrUnknownSlice, sliceID)
	}
	now := m.now()
	m.tripOpenLocked(s, now, reason)
	onTripFn := m.onTrip
	m.mu.Unlock()

	if onTripFn != nil {
		onTripFn(sliceID, reason)
	}
	return nil
}

// ForceDrain administratively places sliceID into StateDraining, rejecting new admissions.
func (m *FSMManager) ForceDrain(sliceID string, reason string) error {
	if reason == "" {
		reason = "operator_force_drain"
	}

	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return fmt.Errorf("%w: %s", ErrUnknownSlice, sliceID)
	}
	s.state = StateDraining
	s.lastTripReason = reason
	s.lastTransitionAt = m.now()
	s.openUntil = time.Time{}
	s.halfOpenSuccesses = 0
	clear(s.activeLeases)
	m.mu.Unlock()
	return nil
}

// Reset administratively restores sliceID to StateClosed and clears consecutive/backoff
// counters and window history while preserving the monotonic TripCount counter.
func (m *FSMManager) Reset(sliceID string) error {
	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return fmt.Errorf("%w: %s", ErrUnknownSlice, sliceID)
	}
	s.state = StateClosed
	s.degraded = false
	s.ewmaTTFTMs = 0
	s.baselineTTFTMs = 0
	s.slowBurnSamples = 0
	s.consecutiveZombies = 0
	s.consecutive5xx = 0
	s.consecutiveTrips = 0
	s.halfOpenSuccesses = 0
	s.consecutiveHealthyScrapes = 0
	s.consecutiveFailedScrapes = 0
	s.lastHalfOpenFailureAt = time.Time{}
	s.lastTripReason = ""
	s.openUntil = time.Time{}
	s.lastTransitionAt = m.now()
	s.clearWindow()
	clear(s.activeLeases)
	m.mu.Unlock()
	return nil
}

// Status returns a value snapshot of sliceID's current breaker status.
func (m *FSMManager) Status(sliceID string) (SliceBreakerStatus, bool) {
	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return SliceBreakerStatus{}, false
	}
	status := m.snapshotSliceLocked(s, m.now())
	m.mu.Unlock()
	return status, true
}

// SnapshotAll returns a freshly allocated map of value snapshots for all managed slices.
func (m *FSMManager) SnapshotAll() map[string]SliceBreakerStatus {
	m.mu.Lock()
	now := m.now()
	out := make(map[string]SliceBreakerStatus, len(m.slices))
	for id, s := range m.slices {
		out[id] = m.snapshotSliceLocked(s, now)
	}
	m.mu.Unlock()
	return out
}

func (m *FSMManager) snapshotSliceLocked(s *sliceBreaker, now time.Time) SliceBreakerStatus {
	s.pruneExpiredLeases(now)
	winZombies, winOutcomes := s.windowTotals(now)
	return SliceBreakerStatus{
		SliceID:            s.sliceID,
		State:              s.state,
		Degraded:           s.degraded,
		Sleeping:           s.sleeping,
		EWMATTFTMs:         s.ewmaTTFTMs,
		BaselineTTFTMs:     s.baselineTTFTMs,
		SlowBurnSamples:    s.slowBurnSamples,
		ConsecutiveZombies: s.consecutiveZombies,
		Consecutive5xx:     s.consecutive5xx,
		WindowZombies:      winZombies,
		WindowOutcomes:     winOutcomes,
		TripCount:          s.tripCount,
		ConsecutiveTrips:   s.consecutiveTrips,
		HalfOpenInFlight:   len(s.activeLeases),
		HalfOpenSuccesses:  s.halfOpenSuccesses,
		LastTripReason:     s.lastTripReason,
		LastTransitionAt:   s.lastTransitionAt,
		OpenUntil:          s.openUntil,
	}
}

// Start launches the background active half-open decode prober if enabled and probe
// targets are configured. Calling Start more than once or after Close is a safe no-op.
func (m *FSMManager) Start(ctx context.Context) {
	m.lifecycleMu.Lock()
	if m.closed || m.started {
		m.lifecycleMu.Unlock()
		return
	}
	runCtx, cancel := context.WithCancel(ctx)
	m.cancel = cancel
	m.started = true

	if m.enabled && m.activeProbeEnabled && len(m.probeTargets) > 0 {
		m.activeProberRunning.Store(true)
		m.wg.Add(1)
		m.lifecycleMu.Unlock()
		go m.probeLoop(runCtx)
		return
	}
	m.lifecycleMu.Unlock()
}

// Close stops any active half-open probe loops, waits for in-flight probe goroutines to
// finish cleanly, and releases idle HTTP transport connections. Safe to call multiple times.
func (m *FSMManager) Close() error {
	m.closeOnce.Do(func() {
		m.lifecycleMu.Lock()
		m.closed = true
		cancel := m.cancel
		m.lifecycleMu.Unlock()

		m.activeProberRunning.Store(false)
		if cancel != nil {
			cancel()
		}
		m.wg.Wait()

		if m.httpClient != nil && m.ownsTransport {
			m.httpClient.CloseIdleConnections()
		}
	})
	return nil
}

type claimedProbe struct {
	target  ProbeTarget
	release func()
}

func (m *FSMManager) probeLoop(ctx context.Context) {
	defer m.wg.Done()

	ticker := time.NewTicker(m.probeInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			m.dispatchDueProbes(ctx)
		}
	}
}

func (m *FSMManager) dispatchDueProbes(ctx context.Context) {
	claims := m.claimActiveProbes()
	for _, claim := range claims {
		m.lifecycleMu.Lock()
		if m.closed || ctx.Err() != nil {
			m.lifecycleMu.Unlock()
			claim.release()
			continue
		}
		m.wg.Add(1)
		m.lifecycleMu.Unlock()

		go func(c claimedProbe) {
			defer m.wg.Done()
			m.executeActiveProbe(ctx, c.target, c.release)
		}(claim)
	}
}

func (m *FSMManager) claimActiveProbes() []claimedProbe {
	m.mu.Lock()
	defer m.mu.Unlock()

	now := m.now()
	var claims []claimedProbe

	for sliceID, target := range m.probeTargets {
		s, ok := m.slices[sliceID]
		if !ok || s.sleeping {
			continue
		}
		s.pruneExpiredLeases(now)

		switch s.state {
		case StateOpen:
			if now.Before(s.openUntil) {
				continue
			}
			s.state = StateHalfOpen
			s.lastTransitionAt = now
			s.halfOpenSuccesses = 0
			clear(s.activeLeases)
		case StateHalfOpen:
			if len(s.activeLeases) >= m.halfOpenMaxProbes {
				continue
			}
		default:
			continue
		}

		m.nextLeaseID++
		leaseID := m.nextLeaseID
		s.activeLeases[leaseID] = now.Add(m.probeLeaseTTL)
		claims = append(claims, claimedProbe{
			target:  target,
			release: m.makeReleaseFunc(sliceID, leaseID),
		})
	}
	return claims
}

type probeProtocolKind uint8

const (
	probeProtocolOpenAI probeProtocolKind = iota
	probeProtocolEmbeddings
	probeProtocolAnthropic
)

func classifyProbeProtocol(protocols []string) probeProtocolKind {
	if len(protocols) == 0 {
		return probeProtocolOpenAI
	}
	hasChat := slices.Contains(protocols, "openai_chat") || slices.Contains(protocols, "openai_completions")
	hasEmbed := slices.Contains(protocols, "openai_embeddings")
	hasAnthropic := slices.Contains(protocols, "anthropic_messages")
	if hasEmbed && !hasChat && !hasAnthropic {
		return probeProtocolEmbeddings
	}
	if hasAnthropic && !hasChat {
		return probeProtocolAnthropic
	}
	return probeProtocolOpenAI
}

func (m *FSMManager) executeActiveProbe(parentCtx context.Context, target ProbeTarget, release func()) {
	// Always release the HALF_OPEN probe lease ONLY AFTER m.RecordOutcome updates FSM state.
	defer release()

	protoKind := classifyProbeProtocol(target.APIProtocols)
	probePath := m.probeEndpointPath
	switch protoKind {
	case probeProtocolEmbeddings:
		probePath = "/v1/embeddings"
	case probeProtocolAnthropic:
		probePath = "/v1/messages"
	}

	payload, err := m.buildProbePayload(target.UpstreamModelID, protoKind, probePath)
	if err != nil {
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			ObservedAt: m.now(),
		})
		return
	}

	parsedBase, err := url.Parse(target.Endpoint)
	if err != nil || (parsedBase.Scheme != "http" && parsedBase.Scheme != "https") || parsedBase.Host == "" || parsedBase.User != nil {
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			ObservedAt: m.now(),
		})
		return
	}

	probeURL := strings.TrimRight(target.Endpoint, "/") + "/" + strings.TrimLeft(probePath, "/")
	probeCtx, cancel := context.WithTimeout(parentCtx, m.probeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodPost, probeURL, bytes.NewReader(payload))
	if err != nil {
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			ObservedAt: m.now(),
		})
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	if protoKind == probeProtocolAnthropic {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	if target.APIKeyEnv != "" {
		if token := os.Getenv(target.APIKeyEnv); token != "" {
			if protoKind == probeProtocolAnthropic {
				req.Header.Set("x-api-key", token)
			} else {
				req.Header.Set("Authorization", "Bearer "+token)
			}
		}
	}

	start := m.now()
	resp, err := m.httpClient.Do(req)
	if err != nil {
		if parentCtx.Err() != nil {
			// Manager is shutting down; release lease without penalizing slice.
			return
		}
		kind := OutcomeTransportError
		if errors.Is(probeCtx.Err(), context.DeadlineExceeded) {
			kind = OutcomeTTFTZombie
		}
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       kind,
			ObservedAt: m.now(),
		})
		return
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxProbeRespBytes))
	elapsedMs := float64(m.now().Sub(start).Microseconds()) / 1000.0

	if readErr != nil {
		if parentCtx.Err() != nil {
			return
		}
		kind := OutcomeTransportError
		if errors.Is(probeCtx.Err(), context.DeadlineExceeded) {
			kind = OutcomeTBTZombie
		}
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       kind,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}

	// Reject 3xx redirects (TRAP-08), 5xx errors, and non-200 responses.
	if resp.StatusCode >= 500 {
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeHTTP5xx,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}
	if resp.StatusCode != http.StatusOK {
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}

	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	if !validateProbeResponse(contentType, body, protoKind) {
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTBTZombie,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}

	m.RecordOutcome(target.SliceID, RequestOutcome{
		Kind:       OutcomeSuccess,
		StatusCode: resp.StatusCode,
		TTFTMs:     elapsedMs,
		ObservedAt: m.now(),
	})
}

func (m *FSMManager) buildProbePayload(modelID string, protoKind probeProtocolKind, probePath string) ([]byte, error) {
	if protoKind == probeProtocolEmbeddings {
		body := struct {
			Model string `json:"model,omitempty"`
			Input string `json:"input"`
		}{
			Model: modelID,
			Input: m.probePrompt,
		}
		return json.Marshal(body)
	}

	if protoKind == probeProtocolAnthropic {
		type anthMessage struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}
		body := struct {
			Model     string        `json:"model,omitempty"`
			MaxTokens int           `json:"max_tokens"`
			Messages  []anthMessage `json:"messages"`
		}{
			Model:     modelID,
			MaxTokens: m.probeMaxTokens,
			Messages:  []anthMessage{{Role: "user", Content: m.probePrompt}},
		}
		return json.Marshal(body)
	}

	if strings.HasSuffix(probePath, "/completions") && !strings.HasSuffix(probePath, "/chat/completions") {
		body := struct {
			Model     string `json:"model,omitempty"`
			Prompt    string `json:"prompt"`
			MaxTokens int    `json:"max_tokens"`
			Stream    bool   `json:"stream"`
		}{
			Model:     modelID,
			Prompt:    m.probePrompt,
			MaxTokens: m.probeMaxTokens,
			Stream:    false,
		}
		return json.Marshal(body)
	}

	type chatMessage struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	body := struct {
		Model     string        `json:"model,omitempty"`
		Messages  []chatMessage `json:"messages"`
		MaxTokens int           `json:"max_tokens"`
		Stream    bool          `json:"stream"`
	}{
		Model: modelID,
		Messages: []chatMessage{
			{Role: "user", Content: m.probePrompt},
		},
		MaxTokens: m.probeMaxTokens,
		Stream:    false,
	}
	return json.Marshal(body)
}

type probeResponseBody struct {
	Choices []struct {
		Text         string  `json:"text"`
		FinishReason *string `json:"finish_reason"`
		Message      *struct {
			Content          string            `json:"content"`
			ReasoningContent string            `json:"reasoning_content"`
			Reasoning        string            `json:"reasoning"`
			Thinking         string            `json:"thinking"`
			ToolCalls        []json.RawMessage `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Data []struct {
		Embedding []float64 `json:"embedding"`
	} `json:"data"`
}

func validateProbeResponse(contentType string, body []byte, protoKind probeProtocolKind) bool {
	if len(bytes.TrimSpace(body)) == 0 {
		return false
	}
	if strings.Contains(contentType, "text/event-stream") {
		r := bufio.NewReader(bytes.NewReader(body))
		for {
			line, err := r.ReadBytes('\n')
			if len(line) > 0 {
				kind := ClassifySSELine(line)
				if kind == SSEFrameSemanticToken || kind == SSEFrameTerminal {
					return true
				}
			}
			if err != nil {
				break
			}
		}
		return false
	}

	var parsed probeResponseBody
	if err := json.Unmarshal(body, &parsed); err != nil {
		return false
	}
	if protoKind == probeProtocolEmbeddings {
		for i := range parsed.Data {
			if len(parsed.Data[i].Embedding) > 0 {
				return true
			}
		}
		return false
	}
	for i := range parsed.Choices {
		ch := &parsed.Choices[i]
		if ch.Text != "" || (ch.FinishReason != nil && *ch.FinishReason != "") {
			return true
		}
		if ch.Message != nil {
			msg := ch.Message
			if msg.Content != "" ||
				msg.ReasoningContent != "" ||
				msg.Reasoning != "" ||
				msg.Thinking != "" ||
				len(msg.ToolCalls) > 0 {
				return true
			}
		}
	}
	for i := range parsed.Content {
		if parsed.Content[i].Text != "" {
			return true
		}
	}
	return false
}
