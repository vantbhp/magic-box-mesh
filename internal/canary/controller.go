// SPDX-License-Identifier: Apache-2.0

package canary

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

var _ CanaryController = (*Controller)(nil)

type windowEntry struct {
	observedAt   time.Time
	isError      bool
	isZombieTrip bool
	ttftMs       float64
	tbtMs        float64
}

type windowStats struct {
	count        int
	errCount     int
	zombieCount  int
	errorRatePct float64
	avgTTFTMs    float64
	avgTBTMs     float64
}

type sampleWindow struct {
	entries []windowEntry
	maxCap  int
}

func newSampleWindow(maxCap int) sampleWindow {
	if maxCap < minWindowSampleCap {
		maxCap = minWindowSampleCap
	}
	return sampleWindow{
		maxCap: maxCap,
	}
}

func (w *sampleWindow) prune(now time.Time, window time.Duration) {
	if len(w.entries) == 0 {
		return
	}
	cutoff := now.Add(-window)
	kept := 0
	for i := range w.entries {
		if !w.entries[i].observedAt.Before(cutoff) {
			if kept != i {
				w.entries[kept] = w.entries[i]
			}
			kept++
		}
	}
	for i := kept; i < len(w.entries); i++ {
		w.entries[i] = windowEntry{}
	}
	w.entries = w.entries[:kept]
}

func (w *sampleWindow) add(entry windowEntry, now time.Time, window time.Duration) {
	w.prune(now, window)
	cutoff := now.Add(-window)
	if entry.observedAt.Before(cutoff) {
		return
	}
	if len(w.entries) >= w.maxCap {
		copy(w.entries, w.entries[1:])
		w.entries[len(w.entries)-1] = entry
		return
	}
	w.entries = append(w.entries, entry)
}

func (w *sampleWindow) stats(now time.Time, window time.Duration) windowStats {
	w.prune(now, window)
	var st windowStats
	st.count = len(w.entries)
	if st.count == 0 {
		return st
	}
	var ttftSum, tbtSum float64
	var ttftCount, tbtCount int
	for i := range w.entries {
		e := w.entries[i]
		if e.isError {
			st.errCount++
		}
		if e.isZombieTrip {
			st.zombieCount++
		}
		if e.ttftMs > 0 {
			ttftSum += e.ttftMs
			ttftCount++
		}
		if e.tbtMs > 0 {
			tbtSum += e.tbtMs
			tbtCount++
		}
	}
	st.errorRatePct = (float64(st.errCount) / float64(st.count)) * 100.0
	if ttftCount > 0 {
		st.avgTTFTMs = ttftSum / float64(ttftCount)
	}
	if tbtCount > 0 {
		st.avgTBTMs = tbtSum / float64(tbtCount)
	}
	return st
}

func (w *sampleWindow) reset() {
	for i := range w.entries {
		w.entries[i] = windowEntry{}
	}
	w.entries = w.entries[:0]
}

type experimentRuntime struct {
	cfg                 planner.CanaryExperimentConfig
	enabledInCfg        bool
	state               ExperimentState
	rollbackReason      string
	rolledBackAt        time.Time
	autoRollbackEnabled bool
	stickyRollback      bool
	minRequestsWindow   int
	window              time.Duration
	maxErrorRatePct     float64
	maxTTFTRatio        float64
	maxTBTRatio         float64
	maxZombieTrips      int
	shadowTimeout       time.Duration
	baselineWin         sampleWindow
	canaryWin           sampleWindow
	shadowDispatched    atomic.Int64
	shadowDropped       atomic.Int64
}

// Controller is the thread-safe default implementation of CanaryController.
type Controller struct {
	cfg                planner.CanaryConfig
	maxShadowBodyBytes int
	now                func() time.Time
	randFloat64        func() float64
	httpClient         *http.Client
	ownedTransport     *http.Transport
	sem                chan struct{}

	baseCtx    context.Context
	baseCancel context.CancelFunc
	wg         sync.WaitGroup
	closeOnce  sync.Once

	mu         sync.RWMutex
	closed     bool
	started    bool
	stopWatch  func() bool
	byID       map[string]*experimentRuntime
	byModel    map[string]*experimentRuntime
	onRollback func(experimentID, canaryPoolID, reason string)
}

// WithHTTPClient injects a custom HTTP client for shadow requests.
// Redirect following is always disabled regardless of the caller client's CheckRedirect.
func WithHTTPClient(client *http.Client) Option {
	return func(c *Controller) {
		if client == nil {
			return
		}
		cloned := *client
		cloned.CheckRedirect = blockShadowRedirects
		c.httpClient = &cloned
		c.ownedTransport = nil
	}
}

// WithClock overrides the wall clock used for sliding windows and timestamps.
func WithClock(now func() time.Time) Option {
	return func(c *Controller) {
		if now != nil {
			c.now = now
		}
	}
}

// WithRandFloat64 overrides the RNG used for non-sticky traffic and shadow sampling.
func WithRandFloat64(fn func() float64) Option {
	return func(c *Controller) {
		if fn != nil {
			c.randFloat64 = fn
		}
	}
}

// NewController constructs a CanaryController from cfg and applies optional overrides.
func NewController(cfg planner.CanaryConfig, opts ...Option) *Controller {
	maxConcurrent := cfg.MaxConcurrentShadow
	if maxConcurrent <= 0 {
		maxConcurrent = defaultMaxConcurrentShadow
	}

	transport := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout:   2 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:        maxConcurrent * 2,
		MaxIdleConnsPerHost: maxConcurrent,
		IdleConnTimeout:     30 * time.Second,
		DisableCompression:  true,
	}

	baseCtx, baseCancel := context.WithCancel(context.Background())

	c := &Controller{
		cfg:                cfg,
		maxShadowBodyBytes: DefaultMaxShadowBodyBytes,
		now:                time.Now,
		randFloat64:        defaultRandFloat64,
		httpClient: &http.Client{
			Transport:     transport,
			CheckRedirect: blockShadowRedirects,
		},
		ownedTransport: transport,
		sem:            make(chan struct{}, maxConcurrent),
		baseCtx:        baseCtx,
		baseCancel:     baseCancel,
		byID:           make(map[string]*experimentRuntime, len(cfg.Experiments)),
		byModel:        make(map[string]*experimentRuntime, len(cfg.Experiments)),
	}

	for _, opt := range opts {
		if opt != nil {
			opt(c)
		}
	}

	for _, expCfg := range cfg.Experiments {
		rt := buildExperimentRuntime(cfg.Enabled, expCfg)
		c.byID[expCfg.ExperimentID] = rt
		if rt.enabledInCfg {
			if _, exists := c.byModel[expCfg.ModelID]; !exists {
				c.byModel[expCfg.ModelID] = rt
			}
		}
	}

	return c
}

func buildExperimentRuntime(globalEnabled bool, expCfg planner.CanaryExperimentConfig) *experimentRuntime {
	expEnabled := globalEnabled && (expCfg.Enabled == nil || *expCfg.Enabled)

	ar := expCfg.AutoRollback
	autoEnabled := ar.Enabled == nil || *ar.Enabled
	sticky := ar.StickyRollback == nil || *ar.StickyRollback

	minReq := ar.MinRequestsWindow
	if minReq <= 0 {
		minReq = defaultMinRequestsWindow
	}
	winSec := ar.WindowSec
	if winSec <= 0 {
		winSec = defaultWindowSec
	}
	maxErrPct := ar.MaxErrorRatePct
	if isInvalidFloat(maxErrPct) || maxErrPct <= 0 {
		maxErrPct = defaultMaxErrorRatePct
	}
	maxTTFT := ar.MaxTTFTRatioVsBaseline
	if isInvalidFloat(maxTTFT) || maxTTFT <= 0 {
		maxTTFT = defaultMaxTTFTRatio
	}
	maxTBT := ar.MaxTBTRatioVsBaseline
	if isInvalidFloat(maxTBT) || maxTBT <= 0 {
		maxTBT = defaultMaxTBTRatio
	}
	maxZombies := ar.MaxZombieTripsInWindow
	if maxZombies <= 0 {
		maxZombies = defaultMaxZombieTrips
	}
	shadowTimeoutMs := expCfg.ShadowTimeoutMs
	if shadowTimeoutMs <= 0 {
		shadowTimeoutMs = defaultShadowTimeoutMs
	}

	state := StateInactive
	if expEnabled {
		state = StateActive
	}

	sampleCap := minWindowSampleCap
	if minReq*4 > sampleCap {
		sampleCap = minReq * 4
	}

	return &experimentRuntime{
		cfg:                 expCfg,
		enabledInCfg:        expEnabled,
		state:               state,
		autoRollbackEnabled: autoEnabled,
		stickyRollback:      sticky,
		minRequestsWindow:   minReq,
		window:              time.Duration(winSec) * time.Second,
		maxErrorRatePct:     maxErrPct,
		maxTTFTRatio:        maxTTFT,
		maxTBTRatio:         maxTBT,
		maxZombieTrips:      maxZombies,
		shadowTimeout:       time.Duration(shadowTimeoutMs) * time.Millisecond,
		baselineWin:         newSampleWindow(sampleCap),
		canaryWin:           newSampleWindow(sampleCap),
	}
}

func defaultRandFloat64() float64 {
	// #nosec G404 -- non-cryptographic canary traffic split sampling
	return rand.Float64()
}

func (c *Controller) nextPct() float64 {
	v := c.randFloat64()
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return 0
	}
	if v >= 1.0 {
		v = math.Nextafter(1.0, 0.0)
	}
	return v * 100.0
}

// stickyBucketPcts deterministically hashes experimentID + "\x00" + sessionKey via SHA-256
// into two independent uniform percentages in [0.0, 100.0): primary split and secondary shadow.
func stickyBucketPcts(experimentID, sessionKey string) (splitPct, shadowPct float64) {
	h := sha256.New()
	_, _ = h.Write([]byte(experimentID))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(sessionKey))
	var sum [sha256.Size]byte
	h.Sum(sum[:0])

	const denom = float64(1 << 53)
	u1 := binary.BigEndian.Uint64(sum[0:8]) >> 11
	u2 := binary.BigEndian.Uint64(sum[8:16]) >> 11
	return (float64(u1) / denom) * 100.0, (float64(u2) / denom) * 100.0
}

// Decide determines whether a request for modelID routes to baseline or canary,
// and whether it should trigger an asynchronous shadow copy.
func (c *Controller) Decide(modelID, sessionKey, headerOverride string) Decision {
	if !c.cfg.Enabled {
		return Decision{
			ModelID: modelID,
			Role:    RoleNone,
		}
	}

	c.mu.RLock()
	exp, ok := c.byModel[modelID]
	if !ok || exp.state == StateInactive {
		c.mu.RUnlock()
		return Decision{
			ModelID: modelID,
			Role:    RoleNone,
		}
	}

	state := exp.state
	expCfg := exp.cfg
	sticky := exp.stickyRollback
	rollbackReason := exp.rollbackReason
	rolledBackAt := exp.rolledBackAt
	window := exp.window
	c.mu.RUnlock()

	if state == StateRolledBack {
		// Sticky rollback latch (default true): always route 100% to baseline,
		// suppress shadow, and ignore all header overrides (including "force")
		// until explicit Resume() is invoked via loopback Admin API.
		if sticky || rolledBackAt.IsZero() || c.now().Sub(rolledBackAt) < window {
			return Decision{
				ExperimentID:   expCfg.ExperimentID,
				ModelID:        modelID,
				Role:           RoleBaseline,
				TargetPoolID:   expCfg.BaselinePoolID,
				ShouldShadow:   false,
				RolledBack:     true,
				RollbackReason: rollbackReason,
			}
		}

		// Non-sticky rollback explicitly configured (StickyRollback=false) and window elapsed.
		c.mu.Lock()
		if exp.state == StateRolledBack && !exp.stickyRollback && !exp.rolledBackAt.IsZero() && c.now().Sub(exp.rolledBackAt) >= exp.window {
			exp.state = StateActive
			exp.rollbackReason = ""
			exp.rolledBackAt = time.Time{}
			exp.baselineWin.reset()
			exp.canaryWin.reset()
		}
		state = exp.state
		rollbackReason = exp.rollbackReason
		c.mu.Unlock()

		if state == StateRolledBack {
			return Decision{
				ExperimentID:   expCfg.ExperimentID,
				ModelID:        modelID,
				Role:           RoleBaseline,
				TargetPoolID:   expCfg.BaselinePoolID,
				ShouldShadow:   false,
				RolledBack:     true,
				RollbackReason: rollbackReason,
			}
		}
	}

	// Active experiment: honor explicit operator override header.
	switch strings.ToLower(strings.TrimSpace(headerOverride)) {
	case "force", "canary":
		return Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleCanary,
			TargetPoolID: expCfg.CanaryPoolID,
			ShouldShadow: false,
		}
	case "baseline", "off", "disable", "none":
		return Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleBaseline,
			TargetPoolID: expCfg.BaselinePoolID,
			ShouldShadow: false,
		}
	case "shadow":
		return Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleBaseline,
			TargetPoolID: expCfg.BaselinePoolID,
			ShouldShadow: true,
			ShadowPoolID: expCfg.CanaryPoolID,
		}
	}

	splitPct := clampPct(expCfg.TrafficSplitPct)
	shadowPct := clampPct(expCfg.ShadowSamplePct)

	useSticky := expCfg.SessionStickiness && sessionKey != ""
	var stickySplit, stickyShadow float64
	if useSticky {
		stickySplit, stickyShadow = stickyBucketPcts(expCfg.ExperimentID, sessionKey)
	}

	switch expCfg.Mode {
	case planner.CanarySplit:
		bucket := stickySplit
		if !useSticky {
			bucket = c.nextPct()
		}
		if splitPct > 0 && (splitPct >= 100.0 || bucket < splitPct) {
			return Decision{
				ExperimentID: expCfg.ExperimentID,
				ModelID:      modelID,
				Role:         RoleCanary,
				TargetPoolID: expCfg.CanaryPoolID,
				ShouldShadow: false,
			}
		}
		return Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleBaseline,
			TargetPoolID: expCfg.BaselinePoolID,
			ShouldShadow: false,
		}

	case planner.CanaryShadow:
		bucket := stickySplit
		if !useSticky {
			bucket = c.nextPct()
		}
		dec := Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleBaseline,
			TargetPoolID: expCfg.BaselinePoolID,
		}
		if shadowPct > 0 && (shadowPct >= 100.0 || bucket < shadowPct) {
			dec.ShouldShadow = true
			dec.ShadowPoolID = expCfg.CanaryPoolID
		}
		return dec

	case planner.CanarySplitAndShadow:
		bucket := stickySplit
		if !useSticky {
			bucket = c.nextPct()
		}
		if splitPct > 0 && (splitPct >= 100.0 || bucket < splitPct) {
			return Decision{
				ExperimentID: expCfg.ExperimentID,
				ModelID:      modelID,
				Role:         RoleCanary,
				TargetPoolID: expCfg.CanaryPoolID,
				ShouldShadow: false,
			}
		}
		dec := Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleBaseline,
			TargetPoolID: expCfg.BaselinePoolID,
		}
		sBucket := stickyShadow
		if !useSticky {
			sBucket = c.nextPct()
		}
		if shadowPct > 0 && (shadowPct >= 100.0 || sBucket < shadowPct) {
			dec.ShouldShadow = true
			dec.ShadowPoolID = expCfg.CanaryPoolID
		}
		return dec

	default:
		return Decision{
			ExperimentID: expCfg.ExperimentID,
			ModelID:      modelID,
			Role:         RoleBaseline,
			TargetPoolID: expCfg.BaselinePoolID,
			ShouldShadow: false,
		}
	}
}

// RecordOutcome ingests a baseline or canary execution sample and evaluates
// sticky auto-rollback thresholds atomically.
func (c *Controller) RecordOutcome(experimentID string, sample OutcomeSample) {
	if sample.Role != RoleBaseline && sample.Role != RoleCanary {
		return
	}

	now := c.now()
	observedAt := sample.ObservedAt
	if observedAt.IsZero() {
		observedAt = now
	}

	entry := windowEntry{
		observedAt:   observedAt,
		isError:      sample.IsError,
		isZombieTrip: sample.IsZombieTrip,
		ttftMs:       sanitizeLatencyMs(sample.TTFTMs),
		tbtMs:        sanitizeLatencyMs(sample.TBTMs),
	}

	var rollbackReason string
	var canaryPoolID string
	var callback func(experimentID, canaryPoolID, reason string)

	c.mu.Lock()
	exp, ok := c.byID[experimentID]
	if !ok {
		c.mu.Unlock()
		return
	}

	switch sample.Role {
	case RoleBaseline:
		exp.baselineWin.add(entry, now, exp.window)
	case RoleCanary:
		exp.canaryWin.add(entry, now, exp.window)
	}

	if exp.state == StateActive && exp.autoRollbackEnabled {
		bStats := exp.baselineWin.stats(now, exp.window)
		cStats := exp.canaryWin.stats(now, exp.window)

		switch {
		case exp.maxZombieTrips >= 1 && cStats.zombieCount >= exp.maxZombieTrips:
			rollbackReason = fmt.Sprintf(
				"canary zombie trips %d reached threshold %d in %ds window",
				cStats.zombieCount, exp.maxZombieTrips, int(exp.window.Seconds()),
			)
		case cStats.count >= exp.minRequestsWindow && cStats.errorRatePct > exp.maxErrorRatePct:
			rollbackReason = fmt.Sprintf(
				"canary error rate %.2f%% exceeded threshold %.2f%% (%d/%d samples)",
				cStats.errorRatePct, exp.maxErrorRatePct, cStats.errCount, cStats.count,
			)
		case cStats.count >= exp.minRequestsWindow && bStats.count >= exp.minRequestsWindow &&
			exp.maxTTFTRatio > 0 && bStats.avgTTFTMs > 0 && cStats.avgTTFTMs > bStats.avgTTFTMs*exp.maxTTFTRatio:
			rollbackReason = fmt.Sprintf(
				"canary avg TTFT %.2fms exceeded %.2fx baseline %.2fms",
				cStats.avgTTFTMs, exp.maxTTFTRatio, bStats.avgTTFTMs,
			)
		case cStats.count >= exp.minRequestsWindow && bStats.count >= exp.minRequestsWindow &&
			exp.maxTBTRatio > 0 && bStats.avgTBTMs > 0 && cStats.avgTBTMs > bStats.avgTBTMs*exp.maxTBTRatio:
			rollbackReason = fmt.Sprintf(
				"canary avg TBT %.2fms exceeded %.2fx baseline %.2fms",
				cStats.avgTBTMs, exp.maxTBTRatio, bStats.avgTBTMs,
			)
		}

		if rollbackReason != "" {
			exp.state = StateRolledBack
			exp.rollbackReason = rollbackReason
			exp.rolledBackAt = now
			canaryPoolID = exp.cfg.CanaryPoolID
			callback = c.onRollback
		}
	}
	c.mu.Unlock()

	if rollbackReason != "" && callback != nil {
		callback(experimentID, canaryPoolID, rollbackReason)
	}
}

// SetOnRollback registers a callback invoked outside the controller lock whenever
// an experiment transitions into StateRolledBack.
func (c *Controller) SetOnRollback(fn func(experimentID, canaryPoolID, reason string)) {
	c.mu.Lock()
	c.onRollback = fn
	c.mu.Unlock()
}

// TriggerRollback manually latches experimentID into StateRolledBack.
func (c *Controller) TriggerRollback(experimentID, reason string) error {
	cleanReason := strings.TrimSpace(reason)
	if cleanReason == "" {
		cleanReason = "manual rollback"
	}

	var shouldNotify bool
	var canaryPoolID string
	var callback func(experimentID, canaryPoolID, reason string)

	c.mu.Lock()
	exp, ok := c.byID[experimentID]
	if !ok {
		c.mu.Unlock()
		return fmt.Errorf("canary experiment %q not found", experimentID)
	}
	if exp.state != StateRolledBack {
		shouldNotify = true
		canaryPoolID = exp.cfg.CanaryPoolID
		callback = c.onRollback
	}
	exp.state = StateRolledBack
	exp.rollbackReason = cleanReason
	exp.rolledBackAt = c.now()
	c.mu.Unlock()

	if shouldNotify && callback != nil {
		callback(experimentID, canaryPoolID, cleanReason)
	}
	return nil
}

// Resume explicitly clears a latched rollback on experimentID and resets its
// sliding evaluation windows back to StateActive.
func (c *Controller) Resume(experimentID string) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	exp, ok := c.byID[experimentID]
	if !ok {
		return fmt.Errorf("canary experiment %q not found", experimentID)
	}
	if !exp.enabledInCfg {
		return fmt.Errorf("canary experiment %q is disabled in configuration", experimentID)
	}

	exp.state = StateActive
	exp.rollbackReason = ""
	exp.rolledBackAt = time.Time{}
	exp.baselineWin.reset()
	exp.canaryWin.reset()
	return nil
}

// Status returns a point-in-time snapshot of experimentID's live state and metrics.
func (c *Controller) Status(experimentID string) (ExperimentStatus, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	exp, ok := c.byID[experimentID]
	if !ok {
		return ExperimentStatus{}, false
	}
	return c.buildStatusLocked(exp, c.now()), true
}

// SnapshotAll returns a freshly allocated map containing snapshots for all configured experiments.
func (c *Controller) SnapshotAll() map[string]ExperimentStatus {
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	out := make(map[string]ExperimentStatus, len(c.byID))
	for id, exp := range c.byID {
		out[id] = c.buildStatusLocked(exp, now)
	}
	return out
}

func (c *Controller) buildStatusLocked(exp *experimentRuntime, now time.Time) ExperimentStatus {
	bStats := exp.baselineWin.stats(now, exp.window)
	cStats := exp.canaryWin.stats(now, exp.window)

	var effSplit, effShadow float64
	if exp.state == StateActive {
		switch exp.cfg.Mode {
		case planner.CanarySplit:
			effSplit = clampPct(exp.cfg.TrafficSplitPct)
		case planner.CanaryShadow:
			effShadow = clampPct(exp.cfg.ShadowSamplePct)
		case planner.CanarySplitAndShadow:
			effSplit = clampPct(exp.cfg.TrafficSplitPct)
			effShadow = clampPct(exp.cfg.ShadowSamplePct)
		}
	}

	return ExperimentStatus{
		ExperimentID:         exp.cfg.ExperimentID,
		ModelID:              exp.cfg.ModelID,
		BaselinePoolID:       exp.cfg.BaselinePoolID,
		CanaryPoolID:         exp.cfg.CanaryPoolID,
		Mode:                 exp.cfg.Mode,
		State:                exp.state,
		EffectiveSplitPct:    effSplit,
		EffectiveShadowPct:   effShadow,
		RollbackReason:       exp.rollbackReason,
		RolledBackAt:         exp.rolledBackAt,
		BaselineSamples:      bStats.count,
		CanarySamples:        cStats.count,
		BaselineErrorRatePct: bStats.errorRatePct,
		CanaryErrorRatePct:   cStats.errorRatePct,
		BaselineAvgTTFTMs:    bStats.avgTTFTMs,
		CanaryAvgTTFTMs:      cStats.avgTTFTMs,
		BaselineAvgTBTMs:     bStats.avgTBTMs,
		CanaryAvgTBTMs:       cStats.avgTBTMs,
		CanaryZombieTrips:    cStats.zombieCount,
		ShadowDispatched:     exp.shadowDispatched.Load(),
		ShadowDropped:        exp.shadowDropped.Load(),
	}
}

// Start binds the controller's shadow lifecycle context to ctx without spawning idle goroutines.
func (c *Controller) Start(ctx context.Context) {
	if ctx == nil {
		return
	}
	c.mu.Lock()
	if c.closed || c.started {
		c.mu.Unlock()
		return
	}
	c.started = true
	c.stopWatch = context.AfterFunc(ctx, c.baseCancel)
	c.mu.Unlock()
}

// Close stops accepting new shadow dispatches, cancels in-flight shadow requests,
// waits for all shadow workers to finish, and closes idle owned transport connections.
func (c *Controller) Close() error {
	c.closeOnce.Do(func() {
		c.mu.Lock()
		c.closed = true
		stopWatch := c.stopWatch
		c.stopWatch = nil
		c.mu.Unlock()

		if stopWatch != nil {
			stopWatch()
		}
		c.baseCancel()
		c.wg.Wait()

		if c.ownedTransport != nil {
			c.ownedTransport.CloseIdleConnections()
		}
	})
	return nil
}

func clampPct(v float64) float64 {
	if isInvalidFloat(v) || v <= 0 {
		return 0
	}
	if v > 100.0 {
		return 100.0
	}
	return v
}

func sanitizeLatencyMs(v float64) float64 {
	if isInvalidFloat(v) || v <= 0 {
		return 0
	}
	return v
}

func isInvalidFloat(v float64) bool {
	return math.IsNaN(v) || math.IsInf(v, 0)
}
