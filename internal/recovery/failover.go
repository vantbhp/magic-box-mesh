// SPDX-License-Identifier: Apache-2.0

package recovery

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	// DefaultFailbackHoldSec is the default anti-flap hold window in seconds before
	// automatic failback from standby_dr or edge_autonomous to primary.
	DefaultFailbackHoldSec = 30
	maxRecentTransitions   = 32
)

// Sentinel errors returned by TierManager manual failover and failback operations.
var (
	ErrUnknownModel        = errors.New("recovery: unknown model")
	ErrInvalidRecoveryRole = errors.New("recovery: invalid recovery role")
)

// RecoveryTierOrder defines the strict failover precedence order.
var RecoveryTierOrder = []planner.RecoveryRole{
	planner.RecoveryRolePrimary,
	planner.RecoveryRoleStandbyDR,
	planner.RecoveryRoleEdgeAutonomous,
}

// NormalizeRecoveryRole normalizes an omitted pool recovery_role to primary.
func NormalizeRecoveryRole(role planner.RecoveryRole) planner.RecoveryRole {
	if role == "" {
		return planner.RecoveryRolePrimary
	}
	return role
}

// IsValidRecoveryRole reports whether role is one of primary, standby_dr, or edge_autonomous.
func IsValidRecoveryRole(role planner.RecoveryRole) bool {
	switch role {
	case planner.RecoveryRolePrimary, planner.RecoveryRoleStandbyDR, planner.RecoveryRoleEdgeAutonomous:
		return true
	default:
		return false
	}
}

// TierRank returns the strict precedence rank of a recovery role (0=primary, 1=standby_dr, 2=edge_autonomous).
func TierRank(role planner.RecoveryRole) int {
	switch NormalizeRecoveryRole(role) {
	case planner.RecoveryRolePrimary:
		return 0
	case planner.RecoveryRoleStandbyDR:
		return 1
	case planner.RecoveryRoleEdgeAutonomous:
		return 2
	default:
		return 3
	}
}

// EffectiveHoldSec returns cfg.Routing.RecoveryFailbackHoldSec or DefaultFailbackHoldSec (30) when unset/<=0.
func EffectiveHoldSec(cfg *planner.MeshConfig) int {
	if cfg != nil && cfg.Routing.RecoveryFailbackHoldSec > 0 {
		return cfg.Routing.RecoveryFailbackHoldSec
	}
	return DefaultFailbackHoldSec
}

// ModelRecoveryStatus captures live failover and anti-flap hold state for one logical model.
type ModelRecoveryStatus struct {
	ModelID             string               `json:"model_id"`
	ActiveTier          planner.RecoveryRole `json:"active_tier"`
	ForcedTier          planner.RecoveryRole `json:"forced_tier,omitempty"`
	PrimaryHealthySince time.Time            `json:"primary_healthy_since,omitzero"`
	FailbackHoldSec     int                  `json:"failback_hold_sec"`
	FailoverCount       int64                `json:"failover_count"`
	LastTransitionAt    time.Time            `json:"last_transition_at,omitzero"`
	LastReason          string               `json:"last_reason,omitempty"`
}

// FailoverTransition records one tier transition event for observability and metrics.
type FailoverTransition struct {
	ModelID      string               `json:"model_id"`
	FromRole     planner.RecoveryRole `json:"from_role"`
	ToRole       planner.RecoveryRole `json:"to_role"`
	Reason       string               `json:"reason"`
	Manual       bool                 `json:"manual"`
	TimestampUTC string               `json:"timestamp_utc"`
}

// RollbackEvent records the latest Golden Vault rollback applied to the live router.
type RollbackEvent struct {
	VaultSHA256      string `json:"vault_sha256"`
	MeshConfigSHA256 string `json:"mesh_config_sha256"`
	Reason           string `json:"reason"`
	TimestampUTC     string `json:"timestamp_utc"`
}

// RecoveryStatusSnapshot is the JSON payload exposed on GET /admin/v1/recovery/status.
type RecoveryStatusSnapshot struct {
	MeshConfigSHA256  string                         `json:"mesh_config_sha256"`
	ActiveVaultSHA256 string                         `json:"active_vault_sha256,omitempty"`
	FailbackHoldSec   int                            `json:"failback_hold_sec"`
	RollbackCount     int64                          `json:"rollback_count"`
	LastRollback      *RollbackEvent                 `json:"last_rollback,omitempty"`
	Models            map[string]ModelRecoveryStatus `json:"models"`
	RecentTransitions []FailoverTransition           `json:"recent_transitions,omitempty"`
	TimestampUTC      string                         `json:"timestamp_utc"`
}

// FailoverCounterSample represents a single labeled Prometheus failover counter series.
type FailoverCounterSample struct {
	ModelID  string
	FromRole planner.RecoveryRole
	ToRole   planner.RecoveryRole
	Count    int64
}

// ModelActiveTier represents one model's current active tier for Prometheus gauge export.
type ModelActiveTier struct {
	ModelID    string
	ActiveTier planner.RecoveryRole
}

// RecoveryMetricsSnapshot provides deterministic sorted recovery metrics for GET /metrics.
type RecoveryMetricsSnapshot struct {
	Failovers     []FailoverCounterSample
	RollbackCount int64
	ActiveTiers   []ModelActiveTier
}

type failoverMetricKey struct {
	modelID  string
	fromRole planner.RecoveryRole
	toRole   planner.RecoveryRole
}

// TierManager coordinates thread-safe per-model autonomous tiered failover
// (primary -> standby_dr -> edge_autonomous), anti-flap hold timers, manual DR drills,
// and Golden Vault rollback audit history.
type TierManager struct {
	clock func() time.Time

	mu                sync.Mutex
	holdSec           int
	strictModels      bool
	activeVaultSHA256 string
	models            map[string]*ModelRecoveryStatus
	failoverTotals    map[failoverMetricKey]int64
	rollbackCount     int64
	lastRollback      *RollbackEvent
	recentTransitions []FailoverTransition
}

// NewTierManager constructs a TierManager initialized from cfg with an optional injectable clock.
func NewTierManager(cfg *planner.MeshConfig, clock func() time.Time) *TierManager {
	if clock == nil {
		clock = time.Now
	}
	holdSec := EffectiveHoldSec(cfg)
	tm := &TierManager{
		clock:          clock,
		holdSec:        holdSec,
		models:         make(map[string]*ModelRecoveryStatus),
		failoverTotals: make(map[failoverMetricKey]int64),
	}
	if cfg != nil {
		tm.SyncConfig(cfg)
	}
	return tm
}

// SyncConfig reconciles configured models and hold window during startup or hot-reload,
// preserving live recovery states for surviving models.
func (tm *TierManager) SyncConfig(cfg *planner.MeshConfig) {
	if cfg == nil {
		return
	}
	tm.mu.Lock()
	defer tm.mu.Unlock()

	tm.holdSec = EffectiveHoldSec(cfg)
	configured := collectConfiguredModelIDs(cfg)
	tm.strictModels = len(configured) > 0

	next := make(map[string]*ModelRecoveryStatus, len(configured))
	for _, mid := range configured {
		if existing, ok := tm.models[mid]; ok {
			cp := *existing
			cp.FailbackHoldSec = tm.holdSec
			next[mid] = &cp
			continue
		}
		next[mid] = &ModelRecoveryStatus{
			ModelID:         mid,
			ActiveTier:      planner.RecoveryRolePrimary,
			FailbackHoldSec: tm.holdSec,
		}
	}
	tm.models = next
}

// SelectActiveTier determines the active recovery tier for modelID given per-tier health
// availability, enforcing strict primary -> standby_dr -> edge_autonomous failover and
// the anti-flap hold timer before automatic failback to primary.
func (tm *TierManager) SelectActiveTier(
	modelID string,
	tierHasHealthy map[planner.RecoveryRole]bool,
) (planner.RecoveryRole, *FailoverTransition) {
	tm.mu.Lock()
	defer tm.mu.Unlock()

	st := tm.getOrInitModelLocked(modelID)
	now := tm.clock().UTC()
	holdDur := time.Duration(st.FailbackHoldSec) * time.Second

	primaryOK := tierHasHealthy[planner.RecoveryRolePrimary]
	standbyOK := tierHasHealthy[planner.RecoveryRoleStandbyDR]
	edgeOK := tierHasHealthy[planner.RecoveryRoleEdgeAutonomous]

	// Manual DR drill override: honor ForcedTier whenever that tier has healthy slices.
	if st.ForcedTier != "" && tierHasHealthy[st.ForcedTier] {
		if st.ActiveTier != st.ForcedTier {
			tr := tm.applyTransitionLocked(st, st.ForcedTier, "forced_recovery_tier", true, now)
			return st.ActiveTier, tr
		}
		return st.ActiveTier, nil
	}

	switch st.ActiveTier {
	case planner.RecoveryRolePrimary:
		st.PrimaryHealthySince = time.Time{}
		if primaryOK {
			return planner.RecoveryRolePrimary, nil
		}
		if standbyOK {
			tr := tm.applyTransitionLocked(st, planner.RecoveryRoleStandbyDR, "primary_unavailable", false, now)
			return st.ActiveTier, tr
		}
		if edgeOK {
			tr := tm.applyTransitionLocked(st, planner.RecoveryRoleEdgeAutonomous, "primary_and_standby_unavailable", false, now)
			return st.ActiveTier, tr
		}
		return planner.RecoveryRolePrimary, nil

	case planner.RecoveryRoleStandbyDR:
		if primaryOK {
			if st.PrimaryHealthySince.IsZero() {
				st.PrimaryHealthySince = now
			}
			if now.Sub(st.PrimaryHealthySince) >= holdDur {
				st.PrimaryHealthySince = time.Time{}
				tr := tm.applyTransitionLocked(st, planner.RecoveryRolePrimary, "primary_recovered_hold_elapsed", false, now)
				return st.ActiveTier, tr
			}
			if !standbyOK {
				if edgeOK {
					tr := tm.applyTransitionLocked(st, planner.RecoveryRoleEdgeAutonomous, "standby_dr_unavailable", false, now)
					return st.ActiveTier, tr
				}
				st.PrimaryHealthySince = time.Time{}
				tr := tm.applyTransitionLocked(st, planner.RecoveryRolePrimary, "standby_dr_unavailable_primary_fallback", false, now)
				return st.ActiveTier, tr
			}
			return planner.RecoveryRoleStandbyDR, nil
		}

		// Primary is unhealthy: reset anti-flap hold timer immediately.
		st.PrimaryHealthySince = time.Time{}
		if standbyOK {
			return planner.RecoveryRoleStandbyDR, nil
		}
		if edgeOK {
			tr := tm.applyTransitionLocked(st, planner.RecoveryRoleEdgeAutonomous, "standby_dr_unavailable", false, now)
			return st.ActiveTier, tr
		}
		return planner.RecoveryRoleStandbyDR, nil

	case planner.RecoveryRoleEdgeAutonomous:
		if primaryOK {
			if st.PrimaryHealthySince.IsZero() {
				st.PrimaryHealthySince = now
			}
			if now.Sub(st.PrimaryHealthySince) >= holdDur {
				st.PrimaryHealthySince = time.Time{}
				tr := tm.applyTransitionLocked(st, planner.RecoveryRolePrimary, "primary_recovered_hold_elapsed", false, now)
				return st.ActiveTier, tr
			}
			if !edgeOK {
				if standbyOK {
					tr := tm.applyTransitionLocked(st, planner.RecoveryRoleStandbyDR, "edge_autonomous_unavailable", false, now)
					return st.ActiveTier, tr
				}
				st.PrimaryHealthySince = time.Time{}
				tr := tm.applyTransitionLocked(st, planner.RecoveryRolePrimary, "edge_autonomous_unavailable_primary_fallback", false, now)
				return st.ActiveTier, tr
			}
			return planner.RecoveryRoleEdgeAutonomous, nil
		}

		// Primary is unhealthy: reset anti-flap hold timer immediately.
		st.PrimaryHealthySince = time.Time{}
		if edgeOK {
			return planner.RecoveryRoleEdgeAutonomous, nil
		}
		if standbyOK {
			tr := tm.applyTransitionLocked(st, planner.RecoveryRoleStandbyDR, "edge_autonomous_unavailable", false, now)
			return st.ActiveTier, tr
		}
		return planner.RecoveryRoleEdgeAutonomous, nil

	default:
		st.ActiveTier = planner.RecoveryRolePrimary
		st.PrimaryHealthySince = time.Time{}
		return planner.RecoveryRolePrimary, nil
	}
}

// ForceFailover pins modelID to targetRole for a manual disaster-recovery drill.
func (tm *TierManager) ForceFailover(modelID string, targetRole planner.RecoveryRole, reason string) error {
	modelID = strings.TrimSpace(modelID)
	if modelID == "" {
		return fmt.Errorf("%w: empty model_id", ErrUnknownModel)
	}
	if !IsValidRecoveryRole(targetRole) {
		return fmt.Errorf("%w: %q (expected primary, standby_dr, or edge_autonomous)", ErrInvalidRecoveryRole, targetRole)
	}

	tm.mu.Lock()
	defer tm.mu.Unlock()

	st, ok := tm.lookupModelForControlLocked(modelID)
	if !ok {
		return fmt.Errorf("%w: %s", ErrUnknownModel, modelID)
	}

	reason = strings.TrimSpace(reason)
	if reason == "" {
		reason = fmt.Sprintf("manual failover to %s", targetRole)
	}
	now := tm.clock().UTC()

	st.ForcedTier = targetRole
	st.PrimaryHealthySince = time.Time{}
	if st.ActiveTier != targetRole {
		tm.applyTransitionLocked(st, targetRole, reason, true, now)
	} else {
		st.LastReason = reason
	}
	return nil
}

// ForceFailback clears any forced DR tier on modelID and immediately restores primary.
func (tm *TierManager) ForceFailback(modelID string, reason string) error {
	modelID = strings.TrimSpace(modelID)
	if modelID == "" {
		return fmt.Errorf("%w: empty model_id", ErrUnknownModel)
	}

	tm.mu.Lock()
	defer tm.mu.Unlock()

	st, ok := tm.lookupModelForControlLocked(modelID)
	if !ok {
		return fmt.Errorf("%w: %s", ErrUnknownModel, modelID)
	}

	reason = strings.TrimSpace(reason)
	if reason == "" {
		reason = "manual failback to primary"
	}
	now := tm.clock().UTC()

	st.ForcedTier = ""
	st.PrimaryHealthySince = time.Time{}
	if st.ActiveTier != planner.RecoveryRolePrimary {
		tm.applyTransitionLocked(st, planner.RecoveryRolePrimary, reason, true, now)
	} else {
		st.LastReason = reason
	}
	return nil
}

// ModelStatus returns a value copy of the current live recovery status for modelID.
func (tm *TierManager) ModelStatus(modelID string) (ModelRecoveryStatus, bool) {
	tm.mu.Lock()
	defer tm.mu.Unlock()
	st, ok := tm.models[modelID]
	if !ok {
		return ModelRecoveryStatus{}, false
	}
	return *st, true
}

// SetActiveVaultSHA256 records the verified Golden Vault SHA-256 baseline active on the router.
func (tm *TierManager) SetActiveVaultSHA256(vaultSHA string) {
	tm.mu.Lock()
	defer tm.mu.Unlock()
	tm.activeVaultSHA256 = strings.ToLower(strings.TrimSpace(vaultSHA))
}

// ActiveVaultSHA256 returns the currently active verified Golden Vault SHA-256 digest.
func (tm *TierManager) ActiveVaultSHA256() string {
	tm.mu.Lock()
	defer tm.mu.Unlock()
	return tm.activeVaultSHA256
}

// RecordRollback increments the rollback counter, updates the active vault SHA-256
// atomically, and records the latest Golden Vault rollback.
func (tm *TierManager) RecordRollback(vaultSHA, meshSHA, reason string) {
	tm.mu.Lock()
	defer tm.mu.Unlock()

	vaultSHA = strings.ToLower(strings.TrimSpace(vaultSHA))
	reason = strings.TrimSpace(reason)
	if reason == "" {
		reason = "golden vault rollback"
	}
	tm.activeVaultSHA256 = vaultSHA
	tm.rollbackCount++
	tm.lastRollback = &RollbackEvent{
		VaultSHA256:      vaultSHA,
		MeshConfigSHA256: meshSHA,
		Reason:           reason,
		TimestampUTC:     tm.clock().UTC().Format(time.RFC3339),
	}
}

// StatusSnapshot returns a point-in-time copy of all live recovery state for Admin API exposure.
func (tm *TierManager) StatusSnapshot(meshConfigSHA string) RecoveryStatusSnapshot {
	tm.mu.Lock()
	defer tm.mu.Unlock()

	modelsOut := make(map[string]ModelRecoveryStatus, len(tm.models))
	for id, st := range tm.models {
		modelsOut[id] = *st
	}

	var lastRB *RollbackEvent
	if tm.lastRollback != nil {
		cp := *tm.lastRollback
		lastRB = &cp
	}

	var transitions []FailoverTransition
	if len(tm.recentTransitions) > 0 {
		transitions = slices.Clone(tm.recentTransitions)
	}

	return RecoveryStatusSnapshot{
		MeshConfigSHA256:  meshConfigSHA,
		ActiveVaultSHA256: tm.activeVaultSHA256,
		FailbackHoldSec:   tm.holdSec,
		RollbackCount:     tm.rollbackCount,
		LastRollback:      lastRB,
		Models:            modelsOut,
		RecentTransitions: transitions,
		TimestampUTC:      tm.clock().UTC().Format(time.RFC3339),
	}
}

// MetricsSnapshot returns deterministically sorted Prometheus metric series for recovery observability.
func (tm *TierManager) MetricsSnapshot() RecoveryMetricsSnapshot {
	tm.mu.Lock()
	defer tm.mu.Unlock()

	failovers := make([]FailoverCounterSample, 0, len(tm.failoverTotals))
	for k, cnt := range tm.failoverTotals {
		failovers = append(failovers, FailoverCounterSample{
			ModelID:  k.modelID,
			FromRole: k.fromRole,
			ToRole:   k.toRole,
			Count:    cnt,
		})
	}
	slices.SortFunc(failovers, func(a, b FailoverCounterSample) int {
		if c := cmp.Compare(a.ModelID, b.ModelID); c != 0 {
			return c
		}
		if c := cmp.Compare(a.FromRole, b.FromRole); c != 0 {
			return c
		}
		return cmp.Compare(a.ToRole, b.ToRole)
	})

	activeTiers := make([]ModelActiveTier, 0, len(tm.models))
	for id, st := range tm.models {
		activeTiers = append(activeTiers, ModelActiveTier{
			ModelID:    id,
			ActiveTier: st.ActiveTier,
		})
	}
	slices.SortFunc(activeTiers, func(a, b ModelActiveTier) int {
		return cmp.Compare(a.ModelID, b.ModelID)
	})

	return RecoveryMetricsSnapshot{
		Failovers:     failovers,
		RollbackCount: tm.rollbackCount,
		ActiveTiers:   activeTiers,
	}
}

func (tm *TierManager) getOrInitModelLocked(modelID string) *ModelRecoveryStatus {
	if st, ok := tm.models[modelID]; ok {
		return st
	}
	st := &ModelRecoveryStatus{
		ModelID:         modelID,
		ActiveTier:      planner.RecoveryRolePrimary,
		FailbackHoldSec: tm.holdSec,
	}
	tm.models[modelID] = st
	return st
}

func (tm *TierManager) lookupModelForControlLocked(modelID string) (*ModelRecoveryStatus, bool) {
	if st, ok := tm.models[modelID]; ok {
		return st, true
	}
	if tm.strictModels {
		return nil, false
	}
	return tm.getOrInitModelLocked(modelID), true
}

func (tm *TierManager) applyTransitionLocked(
	st *ModelRecoveryStatus,
	toRole planner.RecoveryRole,
	reason string,
	manual bool,
	now time.Time,
) *FailoverTransition {
	fromRole := st.ActiveTier
	st.ActiveTier = toRole
	st.FailoverCount++
	st.LastTransitionAt = now
	st.LastReason = reason

	key := failoverMetricKey{
		modelID:  st.ModelID,
		fromRole: fromRole,
		toRole:   toRole,
	}
	tm.failoverTotals[key]++

	tr := FailoverTransition{
		ModelID:      st.ModelID,
		FromRole:     fromRole,
		ToRole:       toRole,
		Reason:       reason,
		Manual:       manual,
		TimestampUTC: now.Format(time.RFC3339),
	}
	tm.recentTransitions = append(tm.recentTransitions, tr)
	if len(tm.recentTransitions) > maxRecentTransitions {
		tm.recentTransitions = slices.Clone(tm.recentTransitions[len(tm.recentTransitions)-maxRecentTransitions:])
	}
	return &tr
}

func collectConfiguredModelIDs(cfg *planner.MeshConfig) []string {
	seen := make(map[string]bool)
	var ids []string
	for _, m := range cfg.Models {
		if m.ModelID != "" && !seen[m.ModelID] {
			seen[m.ModelID] = true
			ids = append(ids, m.ModelID)
		}
	}
	for _, p := range cfg.Pools {
		if p.ModelID != "" && !seen[p.ModelID] {
			seen[p.ModelID] = true
			ids = append(ids, p.ModelID)
		}
	}
	slices.Sort(ids)
	return ids
}
