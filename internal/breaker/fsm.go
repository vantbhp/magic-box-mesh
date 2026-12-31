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
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	defaultConsecutiveStalls = 3
	defaultConsecutive5xx    = 3
	defaultWindowSec         = 30
	defaultMinWindowSamples  = 5
	defaultZombieRateThresh  = 0.50
	defaultOpenCooldown      = 15 * time.Second
	defaultMaxCooldown       = 120 * time.Second
	defaultHalfOpenMaxProbes = 1
	defaultProbeEndpointPath = "/v1/chat/completions"
	defaultProbePrompt       = "ping"
	defaultProbeMaxTokens    = 4
	defaultProbeTimeout      = 5 * time.Second
	defaultSuccessThreshold  = 2
	minProbeInterval         = 50 * time.Millisecond
	maxProbeInterval         = 1 * time.Second
	minProbeLeaseTTL         = 1 * time.Second
	maxProbeRespBytes        = 64 * 1024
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
	sliceID            string
	state              State
	consecutiveZombies int
	consecutive5xx     int
	tripCount          int
	halfOpenSuccesses  int
	lastTripReason     string
	lastTransitionAt   time.Time
	openUntil          time.Time
	buckets            []windowBucket
	activeLeases       map[uint64]time.Time
	lastTelemetry      TelemetrySample
	hasTelemetry       bool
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

	now           func() time.Time
	httpClient    *http.Client
	ownsTransport bool
	probeTargets  map[string]ProbeTarget

	mu          sync.Mutex
	slices      map[string]*sliceBreaker
	nextLeaseID uint64
	onTrip      func(sliceID string, reason string)

	activeProberRunning atomic.Bool
	lifecycleMu         sync.Mutex
	started             bool
	closed              bool
	baseCtx             context.Context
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

	m := &FSMManager{
		enabled:                 enabled,
		consecutiveStallsToTrip: consecutiveStalls,
		consecutive5xxToTrip:    consecutive5xx,
		windowSec:               windowSec,
		minWindowSamples:        minWindowSamples,
		zombieRateThreshold:     zombieRate,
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

	var (
		tripped  bool
		reason   string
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

	switch outcome.Kind {
	case OutcomeSuccess:
		switch s.state {
		case StateClosed:
			s.consecutiveZombies = 0
			s.consecutive5xx = 0
			s.recordWindow(now, false)
		case StateHalfOpen:
			s.consecutiveZombies = 0
			s.consecutive5xx = 0
			s.halfOpenSuccesses++
			if s.halfOpenSuccesses >= m.successThreshold {
				s.state = StateClosed
				s.tripCount = 0
				s.halfOpenSuccesses = 0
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
				reason = fmt.Sprintf("consecutive_%s:%d", outcome.Kind, s.consecutiveZombies)
				m.tripOpenLocked(s, now, reason)
				tripped = true
				onTripFn = m.onTrip
			case winOutcomes >= m.minWindowSamples && float64(winZombies)/float64(winOutcomes) >= m.zombieRateThreshold:
				reason = fmt.Sprintf("window_zombie_rate:%d/%d", winZombies, winOutcomes)
				m.tripOpenLocked(s, now, reason)
				tripped = true
				onTripFn = m.onTrip
			}
		case StateHalfOpen:
			reason = fmt.Sprintf("half_open_%s", outcome.Kind)
			m.tripOpenLocked(s, now, reason)
			tripped = true
			onTripFn = m.onTrip
		case StateOpen, StateDraining:
			// Already isolated.
		}

	case OutcomeHTTP5xx, OutcomeTransportError:
		switch s.state {
		case StateClosed:
			s.consecutive5xx++
			if s.consecutive5xx >= m.consecutive5xxToTrip {
				reason = fmt.Sprintf("consecutive_%s:%d", outcome.Kind, s.consecutive5xx)
				m.tripOpenLocked(s, now, reason)
				tripped = true
				onTripFn = m.onTrip
			}
		case StateHalfOpen:
			reason = fmt.Sprintf("half_open_%s", outcome.Kind)
			m.tripOpenLocked(s, now, reason)
			tripped = true
			onTripFn = m.onTrip
		case StateOpen, StateDraining:
			// Already isolated.
		}
	}

	m.mu.Unlock()

	if tripped && onTripFn != nil {
		onTripFn(sliceID, reason)
	}
}

func (m *FSMManager) tripOpenLocked(s *sliceBreaker, now time.Time, reason string) {
	s.tripCount++
	cooldown := m.computeCooldown(s.tripCount)
	s.state = StateOpen
	s.openUntil = now.Add(cooldown)
	s.lastTransitionAt = now
	s.lastTripReason = reason
	s.halfOpenSuccesses = 0
	clear(s.activeLeases)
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

// ObserveTelemetry records out-of-band telemetry metadata for sliceID without
// spuriously tripping the circuit breaker on missing /metrics endpoints.
func (m *FSMManager) ObserveTelemetry(sliceID string, sample TelemetrySample) {
	m.mu.Lock()
	if s, ok := m.slices[sliceID]; ok {
		if sample.ObservedAt.IsZero() {
			sample.ObservedAt = m.now()
		}
		s.lastTelemetry = sample
		s.hasTelemetry = true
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
	targets := make(map[string]ProbeTarget)
	for i := range pools {
		pool := &pools[i]
		modelID := pool.UpstreamModelID
		if modelID == "" {
			modelID = pool.ModelID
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
			}
		}
	}
	return targets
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

// Reset administratively restores sliceID to StateClosed and clears counters, backoff, and window history.
func (m *FSMManager) Reset(sliceID string) error {
	m.mu.Lock()
	s, ok := m.slices[sliceID]
	if !ok {
		m.mu.Unlock()
		return fmt.Errorf("%w: %s", ErrUnknownSlice, sliceID)
	}
	s.state = StateClosed
	s.consecutiveZombies = 0
	s.consecutive5xx = 0
	s.tripCount = 0
	s.halfOpenSuccesses = 0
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
		ConsecutiveZombies: s.consecutiveZombies,
		Consecutive5xx:     s.consecutive5xx,
		WindowZombies:      winZombies,
		WindowOutcomes:     winOutcomes,
		TripCount:          s.tripCount,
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
	if ctx == nil {
		ctx = context.Background()
	}

	m.lifecycleMu.Lock()
	if m.closed || m.started {
		m.lifecycleMu.Unlock()
		return
	}
	m.baseCtx, m.cancel = context.WithCancel(ctx)
	m.started = true

	if m.enabled && m.activeProbeEnabled && len(m.probeTargets) > 0 {
		m.activeProberRunning.Store(true)
		m.wg.Add(1)
		baseCtx := m.baseCtx
		m.lifecycleMu.Unlock()
		go m.probeLoop(baseCtx)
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
		if !ok {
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

func (m *FSMManager) executeActiveProbe(parentCtx context.Context, target ProbeTarget, release func()) {
	defer release()

	payload, err := m.buildProbePayload(target.UpstreamModelID)
	if err != nil {
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			ObservedAt: m.now(),
		})
		return
	}

	parsedBase, err := url.Parse(target.Endpoint)
	if err != nil || (parsedBase.Scheme != "http" && parsedBase.Scheme != "https") || parsedBase.Host == "" || parsedBase.User != nil {
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			ObservedAt: m.now(),
		})
		return
	}

	probeURL := strings.TrimRight(target.Endpoint, "/") + "/" + strings.TrimLeft(m.probeEndpointPath, "/")
	probeCtx, cancel := context.WithTimeout(parentCtx, m.probeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodPost, probeURL, bytes.NewReader(payload))
	if err != nil {
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			ObservedAt: m.now(),
		})
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	if target.APIKeyEnv != "" {
		if token := os.Getenv(target.APIKeyEnv); token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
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
		release()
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
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       kind,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}

	// Reject 3xx redirects (TRAP-08), 5xx errors, and non-200 responses.
	if resp.StatusCode >= 500 {
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeHTTP5xx,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}
	if resp.StatusCode != http.StatusOK {
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTransportError,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}

	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	if !validateProbeResponse(contentType, body) {
		release()
		m.RecordOutcome(target.SliceID, RequestOutcome{
			Kind:       OutcomeTBTZombie,
			StatusCode: resp.StatusCode,
			ObservedAt: m.now(),
		})
		return
	}

	release()
	m.RecordOutcome(target.SliceID, RequestOutcome{
		Kind:       OutcomeSuccess,
		StatusCode: resp.StatusCode,
		TTFTMs:     elapsedMs,
		ObservedAt: m.now(),
	})
}

func (m *FSMManager) buildProbePayload(modelID string) ([]byte, error) {
	if strings.HasSuffix(m.probeEndpointPath, "/completions") && !strings.HasSuffix(m.probeEndpointPath, "/chat/completions") {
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
}

func validateProbeResponse(contentType string, body []byte) bool {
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
