// SPDX-License-Identifier: Apache-2.0

// Package canary implements surgical kernel canary traffic splitting,
// session-sticky hashing, sticky latched auto-rollback (zero oscillation),
// and a semaphore-bounded, header-sanitized asynchronous shadow dispatcher.
package canary

import (
	"context"
	"net/http"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	// ShadowHeaderName marks outgoing mirrored shadow requests to prevent
	// recursive shadow amplification loops.
	ShadowHeaderName = "X-MagicBox-Shadow"

	// DefaultMaxShadowBodyBytes bounds per-request shadow payload memory to 256 KiB.
	DefaultMaxShadowBodyBytes = 256 * 1024

	defaultMaxConcurrentShadow       = 16
	defaultShadowTimeoutMs           = 10000
	defaultShadowDrainBytes    int64 = 64 * 1024
	defaultMinRequestsWindow         = 20
	defaultWindowSec                 = 60
	defaultMaxErrorRatePct           = 1.0
	defaultMaxTTFTRatio              = 1.50
	defaultMaxTBTRatio               = 1.35
	defaultMaxZombieTrips            = 1
	minWindowSampleCap               = 4096
)

// Role identifies the canary routing role assigned to a request.
type Role string

const (
	RoleNone     Role = "none"
	RoleBaseline Role = "baseline" // USE_PATCH=0
	RoleCanary   Role = "canary"   // USE_PATCH=1
)

// ExperimentState represents the lifecycle state of a canary experiment.
type ExperimentState string

const (
	StateInactive   ExperimentState = "INACTIVE"
	StateActive     ExperimentState = "ACTIVE"
	StateRolledBack ExperimentState = "ROLLED_BACK"
)

// Decision is the routing outcome produced by CanaryController.Decide.
type Decision struct {
	ExperimentID   string `json:"experiment_id,omitempty"`
	ModelID        string `json:"model_id"`
	Role           Role   `json:"role"`
	TargetPoolID   string `json:"target_pool_id,omitempty"`
	ShouldShadow   bool   `json:"should_shadow"`
	ShadowPoolID   string `json:"shadow_pool_id,omitempty"`
	RolledBack     bool   `json:"rolled_back"`
	RollbackReason string `json:"rollback_reason,omitempty"`
}

// ShadowRequest encapsulates an asynchronous best-effort shadow mirror request.
type ShadowRequest struct {
	ExperimentID  string
	TargetPoolID  string
	TargetSlice   planner.SliceConfig
	UpstreamModel string
	Method        string
	Path          string
	RawQuery      string
	Headers       http.Header // Sanitized clone
	Body          []byte      // Immutable copy
	CorrelationID string
}

// OutcomeSample records a single observed baseline or canary execution sample.
type OutcomeSample struct {
	Role         Role
	IsShadow     bool
	IsError      bool
	IsZombieTrip bool
	TTFTMs       float64
	TBTMs        float64
	ObservedAt   time.Time
}

// ExperimentStatus is an immutable snapshot of a canary experiment's live telemetry and state.
type ExperimentStatus struct {
	ExperimentID         string             `json:"experiment_id"`
	ModelID              string             `json:"model_id"`
	BaselinePoolID       string             `json:"baseline_pool_id"`
	CanaryPoolID         string             `json:"canary_pool_id"`
	Mode                 planner.CanaryMode `json:"mode"`
	State                ExperimentState    `json:"state"`
	EffectiveSplitPct    float64            `json:"effective_split_pct"`
	EffectiveShadowPct   float64            `json:"effective_shadow_pct"`
	RollbackAction       string             `json:"rollback_action,omitempty"`
	RollbackReason       string             `json:"rollback_reason,omitempty"`
	RolledBackAt         time.Time          `json:"rolled_back_at,omitempty"`
	BaselineSamples      int                `json:"baseline_samples"`
	CanarySamples        int                `json:"canary_samples"`
	BaselineErrorRatePct float64            `json:"baseline_error_rate_pct"`
	CanaryErrorRatePct   float64            `json:"canary_error_rate_pct"`
	BaselineAvgTTFTMs    float64            `json:"baseline_avg_ttft_ms"`
	CanaryAvgTTFTMs      float64            `json:"canary_avg_ttft_ms"`
	BaselineP95TTFTMs    float64            `json:"baseline_p95_ttft_ms"`
	CanaryP95TTFTMs      float64            `json:"canary_p95_ttft_ms"`
	BaselineAvgTBTMs     float64            `json:"baseline_avg_tbt_ms"`
	CanaryAvgTBTMs       float64            `json:"canary_avg_tbt_ms"`
	BaselineP95TBTMs     float64            `json:"baseline_p95_tbt_ms"`
	CanaryP95TBTMs       float64            `json:"canary_p95_tbt_ms"`
	CanaryZombieTrips    int                `json:"canary_zombie_trips"`
	ShadowDispatched     int64              `json:"shadow_dispatched"`
	ShadowDropped        int64              `json:"shadow_dropped"`
	ShadowPanics         int64              `json:"shadow_panics"`
}

// CanaryController manages canary traffic splitting, sticky latched auto-rollback,
// and bounded asynchronous shadow mirroring.
type CanaryController interface {
	Decide(modelID, sessionKey, headerOverride string) Decision
	RecordOutcome(experimentID string, sample OutcomeSample)
	DispatchShadow(req ShadowRequest) bool // Non-blocking semaphore-bounded dispatch
	SetOnRollback(fn func(experimentID, canaryPoolID, reason string))
	TriggerRollback(experimentID, reason string) error
	Resume(experimentID string) error
	Status(experimentID string) (ExperimentStatus, bool)
	SnapshotAll() map[string]ExperimentStatus
	Start(ctx context.Context)
	Close() error
}

// Option customizes a Controller at construction time.
type Option func(*Controller)
