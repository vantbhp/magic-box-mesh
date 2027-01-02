// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	latencyEMAAlpha   = 0.25
	maxErrorDrainSize = 16 << 10
)

// Compile-time interface satisfaction assertion.
var _ MetricsStore = (*Scraper)(nil)

// ScraperOption configures optional dependencies on a Scraper.
type ScraperOption func(*Scraper)

// WithHTTPClient injects a custom HTTP client for scraping.
// The client struct is cloned so the caller's client is never mutated, and
// CheckRedirect is always locked to http.ErrUseLastResponse (TRAP-08).
func WithHTTPClient(client *http.Client) ScraperOption {
	return func(s *Scraper) {
		if client == nil {
			return
		}
		cloned := *client
		cloned.CheckRedirect = blockRedirects
		s.client = &cloned
		s.ownedTransport = nil
	}
}

// WithOnSnapshot registers a callback invoked (outside locks) after every scrape attempt.
func WithOnSnapshot(fn func(SliceMetricsSnapshot)) ScraperOption {
	return func(s *Scraper) {
		s.onSnapshot = fn
	}
}

// WithClock injects a custom clock function for deterministic staleness and unit testing.
func WithClock(now func() time.Time) ScraperOption {
	return func(s *Scraper) {
		if now != nil {
			s.now = now
		}
	}
}

type scrapeTarget struct {
	sliceID     string
	poolID      string
	adapter     planner.TelemetryAdapter
	metricsURL  string
	apiKeyEnv   string
	modelFilter string
	override    *planner.GenericMetricOverride

	scrapeMu sync.Mutex // Prevents overlapping scrapes to the same target.
}

type sliceEntry struct {
	inFlight              atomic.Int64
	prefillTokensInFlight atomic.Int64
	sleeping              atomic.Bool
	adapter               planner.TelemetryAdapter
	snap                  SliceMetricsSnapshot

	// Rolling prefix cache counter tracking (protected by Scraper.mu).
	scrapeSeq       uint64
	hasPrevCounters bool
	prevCacheHits   float64
	prevCacheQuery  float64
	lastRollingRate float64
}

// Scraper periodically scrapes slice Prometheus endpoints, normalizes multi-engine
// metrics, tracks proxy-observed in-flight counts and latencies, and serves lock-safe
// telemetry snapshots via MetricsStore.
type Scraper struct {
	enabled            bool
	scrapeInterval     time.Duration
	scrapeTimeout      time.Duration
	staleAfter         time.Duration
	concurrencyLimit   int
	maxScrapeBodyBytes int64

	client         *http.Client
	ownedTransport *http.Transport
	onSnapshot     func(SliceMetricsSnapshot)
	now            func() time.Time

	mu      sync.RWMutex
	slices  map[string]*sliceEntry
	targets []*scrapeTarget

	lifeMu     sync.Mutex
	started    bool
	closed     bool
	baseCtx    context.Context
	baseCancel context.CancelFunc
	runCtx     context.Context
	runCancel  context.CancelFunc
	runSem     chan struct{}
	wg         sync.WaitGroup
	closeOnce  sync.Once
}

// NewScraper constructs a Scraper for all slices declared across pools.
func NewScraper(cfg planner.TelemetryConfig, pools []planner.PoolConfig, opts ...ScraperOption) *Scraper {
	enabled := true
	if cfg.Enabled != nil {
		enabled = *cfg.Enabled
	}

	intervalMs := cfg.ScrapeIntervalMs
	if intervalMs <= 0 {
		intervalMs = defaultScrapeIntervalMs
	}
	timeoutMs := cfg.ScrapeTimeoutMs
	if timeoutMs <= 0 {
		timeoutMs = defaultScrapeTimeoutMs
	}
	if timeoutMs >= intervalMs {
		if intervalMs > 1 {
			timeoutMs = intervalMs - 1
		} else {
			timeoutMs = 1
		}
	}
	staleMs := cfg.StaleAfterMs
	if staleMs <= 0 {
		staleMs = intervalMs * 3
	}
	concurrency := cfg.ConcurrencyLimit
	if concurrency <= 0 {
		concurrency = defaultConcurrencyLimit
	}
	maxBody := cfg.MaxScrapeBodyBytes
	if maxBody <= 0 {
		maxBody = DefaultMaxScrapeBodyBytes
	}

	scrapeInterval := time.Duration(intervalMs) * time.Millisecond
	scrapeTimeout := time.Duration(timeoutMs) * time.Millisecond
	staleAfter := time.Duration(staleMs) * time.Millisecond

	tr := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout:   scrapeTimeout,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          concurrency * 2,
		MaxIdleConnsPerHost:   2,
		IdleConnTimeout:       60 * time.Second,
		TLSHandshakeTimeout:   scrapeTimeout,
		ResponseHeaderTimeout: scrapeTimeout,
	}

	baseCtx, baseCancel := context.WithCancel(context.Background())

	s := &Scraper{
		enabled:            enabled,
		scrapeInterval:     scrapeInterval,
		scrapeTimeout:      scrapeTimeout,
		staleAfter:         staleAfter,
		concurrencyLimit:   concurrency,
		maxScrapeBodyBytes: maxBody,
		ownedTransport:     tr,
		client: &http.Client{
			Transport:     tr,
			CheckRedirect: blockRedirects,
		},
		now:        time.Now,
		slices:     make(map[string]*sliceEntry),
		baseCtx:    baseCtx,
		baseCancel: baseCancel,
	}

	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}

	// Register all slices deterministically.
	for _, pool := range pools {
		modelFilter := pool.UpstreamModelID
		if modelFilter == "" {
			modelFilter = pool.ModelID
		}
		for _, sl := range pool.Slices {
			adapter := sl.TelemetryAdapter
			if adapter == "" {
				adapter = planner.AdapterPassiveOnly
			}
			entry := &sliceEntry{
				adapter:         adapter,
				snap:            newEmptySnapshot(sl.SliceID, pool.PoolID, adapter),
				lastRollingRate: -1.0,
			}
			if sl.ResidencyPolicy == planner.ResidencyWarmStandbyL1 || sl.ResidencyPolicy == planner.ResidencyColdStandbyL2 {
				entry.sleeping.Store(true)
			}
			s.slices[sl.SliceID] = entry

			if adapter == planner.AdapterPassiveOnly {
				continue
			}

			override := resolveMetricOverride(cfg.Adapters, sl.SliceID, pool.PoolID, adapter)
			s.targets = append(s.targets, &scrapeTarget{
				sliceID:     sl.SliceID,
				poolID:      pool.PoolID,
				adapter:     adapter,
				metricsURL:  buildMetricsURL(sl.Endpoint, sl.MetricsPath),
				apiKeyEnv:   sl.APIKeyEnv,
				modelFilter: modelFilter,
				override:    override,
			})
		}
	}

	sort.Slice(s.targets, func(i, j int) bool {
		return s.targets[i].sliceID < s.targets[j].sliceID
	})

	return s
}

// Start launches per-slice background scraping goroutines bounded by ConcurrencyLimit.
// Calling Start more than once or after Close is a no-op.
func (s *Scraper) Start(ctx context.Context) {
	if !s.enabled {
		return
	}

	s.lifeMu.Lock()
	if s.closed || s.started {
		s.lifeMu.Unlock()
		return
	}
	s.started = true

	runCtx, cancel := context.WithCancel(ctx)
	s.runCtx = runCtx
	s.runCancel = cancel
	sem := make(chan struct{}, s.concurrencyLimit)
	s.runSem = sem
	s.mu.RLock()
	targets := make([]*scrapeTarget, len(s.targets))
	copy(targets, s.targets)
	s.mu.RUnlock()
	targetCount := len(targets)

	for i, target := range targets {
		s.wg.Add(1)
		jitter := computeStartupJitter(i, targetCount, s.scrapeInterval)
		go func(t *scrapeTarget, initialDelay time.Duration) {
			defer s.wg.Done()
			s.runTargetLoop(runCtx, t, initialDelay, sem)
		}(target, jitter)
	}
	s.lifeMu.Unlock()
}

// SyncPools registers any newly added slices from a hot-reloaded config without
// disturbing existing slices' in-flight counters or active scrape loops.
func (s *Scraper) SyncPools(cfg planner.TelemetryConfig, pools []planner.PoolConfig) {
	s.lifeMu.Lock()
	defer s.lifeMu.Unlock()
	if s.closed {
		return
	}

	s.mu.Lock()
	existingTargets := make(map[string]bool, len(s.targets))
	for _, t := range s.targets {
		existingTargets[t.sliceID] = true
	}

	var newTargets []*scrapeTarget
	for _, pool := range pools {
		modelFilter := pool.UpstreamModelID
		if modelFilter == "" {
			modelFilter = pool.ModelID
		}
		for _, sl := range pool.Slices {
			adapter := sl.TelemetryAdapter
			if adapter == "" {
				adapter = planner.AdapterPassiveOnly
			}
			if _, exists := s.slices[sl.SliceID]; !exists {
				entry := &sliceEntry{
					adapter:         adapter,
					snap:            newEmptySnapshot(sl.SliceID, pool.PoolID, adapter),
					lastRollingRate: -1.0,
				}
				if sl.ResidencyPolicy == planner.ResidencyWarmStandbyL1 || sl.ResidencyPolicy == planner.ResidencyColdStandbyL2 {
					entry.sleeping.Store(true)
				}
				s.slices[sl.SliceID] = entry
			}
			if adapter == planner.AdapterPassiveOnly || existingTargets[sl.SliceID] {
				continue
			}
			existingTargets[sl.SliceID] = true
			override := resolveMetricOverride(cfg.Adapters, sl.SliceID, pool.PoolID, adapter)
			t := &scrapeTarget{
				sliceID:     sl.SliceID,
				poolID:      pool.PoolID,
				adapter:     adapter,
				metricsURL:  buildMetricsURL(sl.Endpoint, sl.MetricsPath),
				apiKeyEnv:   sl.APIKeyEnv,
				modelFilter: modelFilter,
				override:    override,
			}
			s.targets = append(s.targets, t)
			newTargets = append(newTargets, t)
		}
	}
	sort.Slice(s.targets, func(i, j int) bool {
		return s.targets[i].sliceID < s.targets[j].sliceID
	})
	s.mu.Unlock()

	if s.enabled && s.started && s.runCtx != nil && s.runSem != nil {
		for _, target := range newTargets {
			s.wg.Add(1)
			go func(t *scrapeTarget) {
				defer s.wg.Done()
				s.runTargetLoop(s.runCtx, t, 0, s.runSem)
			}(target)
		}
	}
}

func (s *Scraper) runTargetLoop(
	ctx context.Context,
	target *scrapeTarget,
	initialDelay time.Duration,
	sem chan struct{},
) {
	if initialDelay > 0 {
		timer := time.NewTimer(initialDelay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-s.baseCtx.Done():
			timer.Stop()
			return
		case <-timer.C:
		}
	}

	s.scrapeWithSem(ctx, target, sem)

	ticker := time.NewTicker(s.scrapeInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-s.baseCtx.Done():
			return
		case <-ticker.C:
			s.scrapeWithSem(ctx, target, sem)
		}
	}
}

func (s *Scraper) scrapeWithSem(ctx context.Context, target *scrapeTarget, sem chan struct{}) {
	select {
	case sem <- struct{}{}:
		defer func() { <-sem }()
	case <-ctx.Done():
		return
	case <-s.baseCtx.Done():
		return
	}
	s.scrapeTarget(ctx, target)
}

// ScrapeOnce executes one bounded concurrent scrape pass across all active slices.
func (s *Scraper) ScrapeOnce(ctx context.Context) {
	if !s.enabled {
		return
	}

	// TRAP-10: Guard wg.Add(1) under lifeMu so Close() can never race ScrapeOnce.
	s.lifeMu.Lock()
	if s.closed {
		s.lifeMu.Unlock()
		return
	}
	s.wg.Add(1)
	s.lifeMu.Unlock()
	defer s.wg.Done()

	s.mu.RLock()
	targets := make([]*scrapeTarget, len(s.targets))
	copy(targets, s.targets)
	s.mu.RUnlock()
	if len(targets) == 0 {
		return
	}

	scrapeCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	//nolint:contextcheck // Bridges Scraper Close() lifecycle context to caller scrapeCtx.
	stopCancel := context.AfterFunc(s.baseCtx, cancel)
	defer stopCancel()

	sem := make(chan struct{}, s.concurrencyLimit)
	var localWG sync.WaitGroup
	for _, target := range targets {
		localWG.Add(1)
		go func(t *scrapeTarget) {
			defer localWG.Done()
			s.scrapeWithSem(scrapeCtx, t, sem)
		}(target)
	}
	localWG.Wait()
}

// Close stops all background scrapes, waits for in-flight scrapes to finish, and
// closes idle connections on any owned HTTP transport.
func (s *Scraper) Close() error {
	s.closeOnce.Do(func() {
		s.lifeMu.Lock()
		s.closed = true
		runCancel := s.runCancel
		s.lifeMu.Unlock()

		if runCancel != nil {
			runCancel()
		}
		s.baseCancel()
		s.wg.Wait()

		if s.ownedTransport != nil {
			s.ownedTransport.CloseIdleConnections()
		}
	})
	return nil
}

// Get returns a value copy of the latest snapshot for sliceID with Fresh evaluated at now.
func (s *Scraper) Get(sliceID string) (SliceMetricsSnapshot, bool) {
	now := s.now()
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	if !ok {
		s.mu.RUnlock()
		return SliceMetricsSnapshot{}, false
	}
	snap := entry.snap
	snap.LocalInFlight = entry.inFlight.Load()
	snap.LocalPrefillTokensInFlight = entry.prefillTokensInFlight.Load()
	snap.Fresh = s.isFreshEntry(entry, now)
	s.mu.RUnlock()
	return snap, true
}

// SnapshotAll returns a freshly allocated map containing value copies of every slice snapshot.
func (s *Scraper) SnapshotAll() map[string]SliceMetricsSnapshot {
	now := s.now()
	s.mu.RLock()
	out := make(map[string]SliceMetricsSnapshot, len(s.slices))
	for id, entry := range s.slices {
		snap := entry.snap
		snap.LocalInFlight = entry.inFlight.Load()
		snap.LocalPrefillTokensInFlight = entry.prefillTokensInFlight.Load()
		snap.Fresh = s.isFreshEntry(entry, now)
		out[id] = snap
	}
	s.mu.RUnlock()
	return out
}

// IsFresh reports whether sliceID has a fresh successful telemetry observation at now.
func (s *Scraper) IsFresh(sliceID string, now time.Time) bool {
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	if !ok {
		s.mu.RUnlock()
		return false
	}
	fresh := s.isFreshEntry(entry, now)
	s.mu.RUnlock()
	return fresh
}

// LocalInFlight returns the proxy's current atomic in-flight request count for sliceID.
func (s *Scraper) LocalInFlight(sliceID string) int64 {
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	s.mu.RUnlock()
	if !ok {
		return 0
	}
	return entry.inFlight.Load()
}

// IncInFlight atomically increments and returns the proxy in-flight request count for sliceID.
func (s *Scraper) IncInFlight(sliceID string) int64 {
	entry := s.getOrCreateEntry(sliceID)
	return entry.inFlight.Add(1)
}

// DecInFlight atomically decrements the proxy in-flight count for sliceID without underflowing below zero.
func (s *Scraper) DecInFlight(sliceID string) int64 {
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	s.mu.RUnlock()
	if !ok {
		return 0
	}
	for {
		cur := entry.inFlight.Load()
		if cur <= 0 {
			return 0
		}
		if entry.inFlight.CompareAndSwap(cur, cur-1) {
			return cur - 1
		}
	}
}

// LocalPrefillTokensInFlight returns the proxy's current atomic prefill token count in flight for sliceID.
func (s *Scraper) LocalPrefillTokensInFlight(sliceID string) int64 {
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	s.mu.RUnlock()
	if !ok {
		return 0
	}
	return entry.prefillTokensInFlight.Load()
}

// AddPrefillTokensInFlight atomically adjusts prefill tokens in flight for sliceID,
// clamping at zero so releases never underflow below zero.
func (s *Scraper) AddPrefillTokensInFlight(sliceID string, delta int64) int64 {
	if delta == 0 {
		return s.LocalPrefillTokensInFlight(sliceID)
	}
	if delta > 0 {
		entry := s.getOrCreateEntry(sliceID)
		return entry.prefillTokensInFlight.Add(delta)
	}
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	s.mu.RUnlock()
	if !ok {
		return 0
	}
	for {
		cur := entry.prefillTokensInFlight.Load()
		next := cur + delta
		if next < 0 {
			next = 0
		}
		if cur == next {
			return next
		}
		if entry.prefillTokensInFlight.CompareAndSwap(cur, next) {
			return next
		}
	}
}

// SetSliceSleeping marks sliceID as sleeping or awake so sleeping slices are skipped
// cleanly during background scrapes without accumulating scrape-failure penalties.
func (s *Scraper) SetSliceSleeping(sliceID string, sleeping bool) {
	entry := s.getOrCreateEntry(sliceID)
	entry.sleeping.Store(sleeping)
}

// IsSliceSleeping reports whether sliceID is currently marked sleeping on the scraper.
func (s *Scraper) IsSliceSleeping(sliceID string) bool {
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	s.mu.RUnlock()
	if !ok {
		return false
	}
	return entry.sleeping.Load()
}

// ObserveProxyLatency updates exponentially smoothed TTFT and TBT latency observations (in ms).
func (s *Scraper) ObserveProxyLatency(sliceID string, ttftMs, tbtMs float64) {
	validTTFT := ttftMs > 0 && !math.IsNaN(ttftMs) && !math.IsInf(ttftMs, 0)
	validTBT := tbtMs > 0 && !math.IsNaN(tbtMs) && !math.IsInf(tbtMs, 0)
	if !validTTFT && !validTBT {
		return
	}

	s.mu.Lock()
	entry, ok := s.slices[sliceID]
	if !ok {
		entry = &sliceEntry{
			adapter:         planner.AdapterPassiveOnly,
			snap:            newEmptySnapshot(sliceID, "", planner.AdapterPassiveOnly),
			lastRollingRate: -1.0,
		}
		s.slices[sliceID] = entry
	}
	if validTTFT {
		if entry.snap.ObservedTTFTMs <= 0 {
			entry.snap.ObservedTTFTMs = ttftMs
		} else {
			entry.snap.ObservedTTFTMs = latencyEMAAlpha*ttftMs + (1-latencyEMAAlpha)*entry.snap.ObservedTTFTMs
		}
	}
	if validTBT {
		if entry.snap.ObservedTBTMs <= 0 {
			entry.snap.ObservedTBTMs = tbtMs
		} else {
			entry.snap.ObservedTBTMs = latencyEMAAlpha*tbtMs + (1-latencyEMAAlpha)*entry.snap.ObservedTBTMs
		}
	}
	s.mu.Unlock()
}

func (s *Scraper) getOrCreateEntry(sliceID string) *sliceEntry {
	s.mu.RLock()
	entry, ok := s.slices[sliceID]
	s.mu.RUnlock()
	if ok {
		return entry
	}

	s.mu.Lock()
	entry, ok = s.slices[sliceID]
	if !ok {
		entry = &sliceEntry{
			adapter:         planner.AdapterPassiveOnly,
			snap:            newEmptySnapshot(sliceID, "", planner.AdapterPassiveOnly),
			lastRollingRate: -1.0,
		}
		s.slices[sliceID] = entry
	}
	s.mu.Unlock()
	return entry
}

func (s *Scraper) isFreshEntry(entry *sliceEntry, now time.Time) bool {
	if entry.adapter == planner.AdapterPassiveOnly {
		return false
	}
	if !entry.snap.ScrapeOK {
		return false
	}
	if entry.snap.ObservedAt.IsZero() {
		return false
	}
	if now.Before(entry.snap.ObservedAt) {
		return false
	}
	return now.Sub(entry.snap.ObservedAt) <= s.staleAfter
}

func (s *Scraper) scrapeTarget(ctx context.Context, target *scrapeTarget) {
	target.scrapeMu.Lock()
	defer target.scrapeMu.Unlock()

	if ctx.Err() != nil || s.baseCtx.Err() != nil || s.IsSliceSleeping(target.sliceID) {
		return
	}

	reqCtx, cancel := context.WithTimeout(ctx, s.scrapeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, target.metricsURL, nil)
	if err != nil {
		s.recordFailure(target, fmt.Sprintf("build scrape request: %v", err), false)
		return
	}
	req.Header.Set("Accept", "text/plain; version=0.0.4, text/plain; q=0.5")
	if target.apiKeyEnv != "" {
		if token := os.Getenv(target.apiKeyEnv); token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
	}

	resp, err := s.client.Do(req) // #nosec G107,G704 -- endpoint URLs are operator-validated in planner with redirects disabled.
	if err != nil {
		s.recordFailure(target, fmt.Sprintf("scrape failed: %v", err), false)
		return
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	// TRAP-08: Reject any 3xx redirect response without following it.
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxErrorDrainSize))
		s.recordFailure(target, fmt.Sprintf("scrape redirect blocked: HTTP %d", resp.StatusCode), false)
		return
	}

	if resp.StatusCode == http.StatusNotFound {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxErrorDrainSize))
		s.recordFailure(target, "metrics endpoint returned HTTP 404", true)
		return
	}

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxErrorDrainSize))
		s.recordFailure(target, fmt.Sprintf("unexpected HTTP status %d", resp.StatusCode), false)
		return
	}

	// TRAP-04: Capture BaselineInFlight immediately when HTTP 200 headers arrive,
	// maximally aligned with backend metric serialization time.
	baselineInFlight := s.LocalInFlight(target.sliceID)

	parsed, meta, parseErr := parsePrometheusStreamDetailed(
		resp.Body,
		target.adapter,
		target.modelFilter,
		target.override,
		s.maxScrapeBodyBytes,
	)
	if parseErr != nil {
		s.recordFailure(target, fmt.Sprintf("read metrics body: %v", parseErr), false)
		return
	}

	observedAt := s.now()

	s.mu.Lock()
	entry, ok := s.slices[target.sliceID]
	if !ok {
		entry = &sliceEntry{
			adapter:         target.adapter,
			snap:            newEmptySnapshot(target.sliceID, target.poolID, target.adapter),
			lastRollingRate: -1.0,
		}
		s.slices[target.sliceID] = entry
	}
	if entry.sleeping.Load() {
		s.mu.Unlock()
		return
	}

	// Preserve proxy-observed latencies across scrapes.
	entry.scrapeSeq++
	parsed.SliceID = target.sliceID
	parsed.PoolID = target.poolID
	parsed.Adapter = target.adapter
	parsed.BaselineInFlight = baselineInFlight
	parsed.ObservedTTFTMs = entry.snap.ObservedTTFTMs
	parsed.ObservedTBTMs = entry.snap.ObservedTBTMs
	parsed.ObservedAt = observedAt
	parsed.ScrapeSeq = entry.scrapeSeq
	parsed.ScrapeOK = true
	parsed.Fresh = true
	parsed.LastError = ""

	// TRAP-11: Rolling counter delta with counter-reset guard (curr < prev).
	if meta.hasCacheCounters {
		currHits := parsed.PrefixCacheHits
		currQueries := parsed.PrefixCacheQuery
		if entry.hasPrevCounters {
			reset := currHits < entry.prevCacheHits || currQueries < entry.prevCacheQuery
			var deltaHits, deltaQueries float64
			if reset {
				deltaHits = currHits
				deltaQueries = currQueries
			} else {
				deltaHits = currHits - entry.prevCacheHits
				deltaQueries = currQueries - entry.prevCacheQuery
			}
			switch {
			case deltaQueries > 0:
				rate := clamp01(deltaHits / deltaQueries)
				entry.lastRollingRate = rate
				parsed.CacheHitRate = rate
			case reset:
				// Reset to zero queries since restart: clear pre-restart rate.
				if meta.hasHitRateGauge {
					entry.lastRollingRate = meta.hitRateGauge
					parsed.CacheHitRate = meta.hitRateGauge
				} else {
					entry.lastRollingRate = -1.0
					parsed.CacheHitRate = -1.0
				}
			case entry.lastRollingRate >= 0:
				// No new queries since last scrape: keep previous rolling hit rate.
				parsed.CacheHitRate = entry.lastRollingRate
			case currQueries > 0:
				rate := clamp01(currHits / currQueries)
				entry.lastRollingRate = rate
				parsed.CacheHitRate = rate
			}
		} else {
			entry.hasPrevCounters = true
			if currQueries > 0 {
				rate := clamp01(currHits / currQueries)
				entry.lastRollingRate = rate
				parsed.CacheHitRate = rate
			} else if meta.hasHitRateGauge {
				entry.lastRollingRate = meta.hitRateGauge
				parsed.CacheHitRate = meta.hitRateGauge
			}
		}
		entry.prevCacheHits = currHits
		entry.prevCacheQuery = currQueries
	}

	entry.snap = parsed
	snapCopy := parsed
	snapCopy.LocalInFlight = entry.inFlight.Load()
	snapCopy.LocalPrefillTokensInFlight = entry.prefillTokensInFlight.Load()
	cb := s.onSnapshot
	s.mu.Unlock()

	if cb != nil {
		cb(snapCopy)
	}
}

func (s *Scraper) recordFailure(target *scrapeTarget, errMsg string, resetToPassive bool) {
	now := s.now()

	s.mu.Lock()
	entry, ok := s.slices[target.sliceID]
	if !ok {
		entry = &sliceEntry{
			adapter:         target.adapter,
			snap:            newEmptySnapshot(target.sliceID, target.poolID, target.adapter),
			lastRollingRate: -1.0,
		}
		s.slices[target.sliceID] = entry
	}
	if entry.sleeping.Load() {
		s.mu.Unlock()
		return
	}

	entry.scrapeSeq++
	if resetToPassive || entry.snap.ObservedAt.IsZero() {
		ttft := entry.snap.ObservedTTFTMs
		tbt := entry.snap.ObservedTBTMs
		entry.snap = newEmptySnapshot(target.sliceID, target.poolID, target.adapter)
		entry.snap.ObservedTTFTMs = ttft
		entry.snap.ObservedTBTMs = tbt
		entry.snap.ScrapeSeq = entry.scrapeSeq
		entry.snap.LastError = errMsg
		entry.hasPrevCounters = false
		entry.prevCacheHits = 0
		entry.prevCacheQuery = 0
		entry.lastRollingRate = -1.0
	} else {
		entry.snap.ScrapeOK = false
		entry.snap.ScrapeSeq = entry.scrapeSeq
		entry.snap.LastError = errMsg
		entry.snap.Fresh = s.isFreshEntry(entry, now)
	}

	snapCopy := entry.snap
	snapCopy.LocalInFlight = entry.inFlight.Load()
	snapCopy.LocalPrefillTokensInFlight = entry.prefillTokensInFlight.Load()
	cb := s.onSnapshot
	s.mu.Unlock()

	if cb != nil {
		cb(snapCopy)
	}
}

func blockRedirects(*http.Request, []*http.Request) error {
	return http.ErrUseLastResponse
}

func buildMetricsURL(endpoint, metricsPath string) string {
	if metricsPath == "" {
		metricsPath = "/metrics"
	}
	if !strings.HasPrefix(metricsPath, "/") {
		metricsPath = "/" + metricsPath
	}
	return strings.TrimRight(endpoint, "/") + metricsPath
}

func resolveMetricOverride(
	adapters map[string]planner.GenericMetricOverride,
	sliceID, poolID string,
	adapter planner.TelemetryAdapter,
) *planner.GenericMetricOverride {
	if len(adapters) == 0 {
		return nil
	}
	if ov, ok := adapters[sliceID]; ok {
		cp := ov
		return &cp
	}
	if ov, ok := adapters[poolID]; ok {
		cp := ov
		return &cp
	}
	if ov, ok := adapters[string(adapter)]; ok {
		cp := ov
		return &cp
	}
	if adapter == planner.AdapterGeneric {
		if ov, ok := adapters["generic"]; ok {
			cp := ov
			return &cp
		}
	}
	return nil
}

func computeStartupJitter(index, total int, interval time.Duration) time.Duration {
	if total <= 1 || interval <= 0 {
		return 0
	}
	maxJitter := interval / 10
	if maxJitter <= 0 {
		return 0
	}
	return time.Duration(index) * maxJitter / time.Duration(total)
}
