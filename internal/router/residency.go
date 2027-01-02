// SPDX-License-Identifier: Apache-2.0

package router

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

// ResidencyState tracks the bare-metal GPU/Host-RAM lifecycle state of a slice.
type ResidencyState string

const (
	ResidencyStateActive     ResidencyState = "ACTIVE"
	ResidencyStateDraining   ResidencyState = "DRAINING"
	ResidencyStateSleepingL1 ResidencyState = "SLEEPING_L1"
	ResidencyStateSleepingL2 ResidencyState = "SLEEPING_L2"
	ResidencyStateWaking     ResidencyState = "WAKING"
	ResidencyStateCold       ResidencyState = "COLD"
)

// AllResidencyStates lists residency states in deterministic order for Prometheus export.
var AllResidencyStates = []ResidencyState{
	ResidencyStateActive,
	ResidencyStateDraining,
	ResidencyStateSleepingL1,
	ResidencyStateSleepingL2,
	ResidencyStateWaking,
	ResidencyStateCold,
}

// Sentinel errors returned by ResidencyManager transitions.
var (
	ErrUnknownResidencySlice = errors.New("router: unknown slice")
	ErrInvalidSleepLevel     = errors.New("router: invalid sleep level (must be 1 or 2)")
	ErrSliceNotDraining      = errors.New("router: slice must be DRAINING before sleeping")
	ErrSliceInFlightNonZero  = errors.New("router: cannot sleep slice while local_in_flight > 0")
)

// ResidencySliceStatus captures a point-in-time snapshot of one slice's residency state.
type ResidencySliceStatus struct {
	SliceID          string         `json:"slice_id"`
	State            ResidencyState `json:"state"`
	SleepLevel       int            `json:"sleep_level,omitempty"`
	Reason           string         `json:"reason,omitempty"`
	LastTransitionAt time.Time      `json:"last_transition_at"`
}

// ResidencyManager provides thread-safe per-slice GPU residency FSM tracking across
// ACTIVE, DRAINING, SLEEPING_L1, SLEEPING_L2, WAKING, and COLD states.
type ResidencyManager struct {
	clock  func() time.Time
	mu     sync.RWMutex
	slices map[string]ResidencySliceStatus
}

// NewResidencyManager initializes per-slice residency states from configured ResidencyPolicy values.
func NewResidencyManager(pools []planner.PoolConfig, clock func() time.Time) *ResidencyManager {
	if clock == nil {
		clock = time.Now
	}
	now := clock()
	rm := &ResidencyManager{
		clock:  clock,
		slices: make(map[string]ResidencySliceStatus),
	}
	for _, p := range pools {
		for _, sl := range p.Slices {
			if sl.SliceID == "" {
				continue
			}
			st, lvl := initialResidencyFromPolicy(sl.ResidencyPolicy)
			rm.slices[sl.SliceID] = ResidencySliceStatus{
				SliceID:          sl.SliceID,
				State:            st,
				SleepLevel:       lvl,
				LastTransitionAt: now,
			}
		}
	}
	return rm
}

func initialResidencyFromPolicy(policy planner.ResidencyPolicy) (ResidencyState, int) {
	switch policy {
	case planner.ResidencyWarmStandbyL1:
		return ResidencyStateSleepingL1, 1
	case planner.ResidencyColdStandbyL2:
		return ResidencyStateSleepingL2, 2
	default:
		return ResidencyStateActive, 0
	}
}

func isSleepingResidency(state ResidencyState) bool {
	switch state {
	case ResidencyStateSleepingL1, ResidencyStateSleepingL2, ResidencyStateCold:
		return true
	default:
		return false
	}
}

// SyncPools reconciles slice membership during hot-reload while preserving live runtime
// states for surviving slices. Returns slice IDs currently in a sleeping state.
func (rm *ResidencyManager) SyncPools(pools []planner.PoolConfig) []string {
	rm.mu.Lock()
	defer rm.mu.Unlock()

	now := rm.clock()
	next := make(map[string]ResidencySliceStatus)
	for _, p := range pools {
		for _, sl := range p.Slices {
			if sl.SliceID == "" {
				continue
			}
			if existing, ok := rm.slices[sl.SliceID]; ok {
				next[sl.SliceID] = existing
				continue
			}
			st, lvl := initialResidencyFromPolicy(sl.ResidencyPolicy)
			next[sl.SliceID] = ResidencySliceStatus{
				SliceID:          sl.SliceID,
				State:            st,
				SleepLevel:       lvl,
				LastTransitionAt: now,
			}
		}
	}
	rm.slices = next

	var sleeping []string
	for sid, status := range rm.slices {
		if isSleepingResidency(status.State) {
			sleeping = append(sleeping, sid)
		}
	}
	slices.Sort(sleeping)
	return sleeping
}

// SleepingSliceIDs returns a deterministically sorted list of slices currently sleeping.
func (rm *ResidencyManager) SleepingSliceIDs() []string {
	rm.mu.RLock()
	defer rm.mu.RUnlock()
	var sleeping []string
	for sid, status := range rm.slices {
		if isSleepingResidency(status.State) {
			sleeping = append(sleeping, sid)
		}
	}
	slices.Sort(sleeping)
	return sleeping
}

// State returns the current ResidencyState of sliceID.
func (rm *ResidencyManager) State(sliceID string) (ResidencyState, bool) {
	rm.mu.RLock()
	st, ok := rm.slices[sliceID]
	rm.mu.RUnlock()
	if !ok {
		return "", false
	}
	return st.State, true
}

// IsActive reports whether sliceID is in ResidencyStateActive.
func (rm *ResidencyManager) IsActive(sliceID string) bool {
	rm.mu.RLock()
	st, ok := rm.slices[sliceID]
	rm.mu.RUnlock()
	if !ok {
		return false
	}
	return st.State == ResidencyStateActive
}

// IsSleeping reports whether sliceID is in SLEEPING_L1, SLEEPING_L2, or COLD state.
func (rm *ResidencyManager) IsSleeping(sliceID string) bool {
	rm.mu.RLock()
	st, ok := rm.slices[sliceID]
	rm.mu.RUnlock()
	return ok && isSleepingResidency(st.State)
}

// Snapshot returns a value copy of sliceID's residency status.
func (rm *ResidencyManager) Snapshot(sliceID string) (ResidencySliceStatus, bool) {
	rm.mu.RLock()
	st, ok := rm.slices[sliceID]
	rm.mu.RUnlock()
	return st, ok
}

// SnapshotAll returns a freshly allocated map of residency statuses for all slices.
func (rm *ResidencyManager) SnapshotAll() map[string]ResidencySliceStatus {
	rm.mu.RLock()
	out := make(map[string]ResidencySliceStatus, len(rm.slices))
	for id, st := range rm.slices {
		out[id] = st
	}
	rm.mu.RUnlock()
	return out
}

// SetDraining transitions sliceID into ResidencyStateDraining, preventing new admissions.
func (rm *ResidencyManager) SetDraining(sliceID, reason string) (ResidencySliceStatus, error) {
	rm.mu.Lock()
	defer rm.mu.Unlock()
	st, ok := rm.slices[sliceID]
	if !ok {
		return ResidencySliceStatus{}, fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	st.State = ResidencyStateDraining
	st.SleepLevel = 0
	st.Reason = reason
	st.LastTransitionAt = rm.clock()
	rm.slices[sliceID] = st
	return st, nil
}

// MarkSleeping transitions sliceID into SLEEPING_L1 (level 1) or SLEEPING_L2 (level 2).
func (rm *ResidencyManager) MarkSleeping(sliceID string, level int, reason string) (ResidencySliceStatus, error) {
	if level != 1 && level != 2 {
		return ResidencySliceStatus{}, fmt.Errorf("%w: got %d", ErrInvalidSleepLevel, level)
	}
	rm.mu.Lock()
	defer rm.mu.Unlock()
	st, ok := rm.slices[sliceID]
	if !ok {
		return ResidencySliceStatus{}, fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	if level == 1 {
		st.State = ResidencyStateSleepingL1
	} else {
		st.State = ResidencyStateSleepingL2
	}
	st.SleepLevel = level
	st.Reason = reason
	st.LastTransitionAt = rm.clock()
	rm.slices[sliceID] = st
	return st, nil
}

// MarkSleepingFromDraining atomically enforces the Drain-Before-Sleep Ring-0 invariant:
// sliceID must already be DRAINING and inFlightFn(sliceID) must be 0 before transitioning
// into SLEEPING_L1 or SLEEPING_L2.
func (rm *ResidencyManager) MarkSleepingFromDraining(
	sliceID string,
	level int,
	reason string,
	inFlightFn func(string) int64,
) (ResidencySliceStatus, error) {
	if level != 1 && level != 2 {
		return ResidencySliceStatus{}, fmt.Errorf("%w: got %d", ErrInvalidSleepLevel, level)
	}
	rm.mu.Lock()
	defer rm.mu.Unlock()
	st, ok := rm.slices[sliceID]
	if !ok {
		return ResidencySliceStatus{}, fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	if st.State != ResidencyStateDraining {
		return st, fmt.Errorf("%w: current state is %s", ErrSliceNotDraining, st.State)
	}
	if inFlightFn != nil {
		if n := inFlightFn(sliceID); n > 0 {
			return st, fmt.Errorf("%w: local_in_flight=%d", ErrSliceInFlightNonZero, n)
		}
	}
	if level == 1 {
		st.State = ResidencyStateSleepingL1
	} else {
		st.State = ResidencyStateSleepingL2
	}
	st.SleepLevel = level
	st.Reason = reason
	st.LastTransitionAt = rm.clock()
	rm.slices[sliceID] = st
	return st, nil
}

// MarkWaking transitions sliceID into ResidencyStateWaking while weights reload into GPU HBM.
func (rm *ResidencyManager) MarkWaking(sliceID, reason string) (ResidencySliceStatus, error) {
	rm.mu.Lock()
	defer rm.mu.Unlock()
	st, ok := rm.slices[sliceID]
	if !ok {
		return ResidencySliceStatus{}, fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	st.State = ResidencyStateWaking
	st.SleepLevel = 0
	st.Reason = reason
	st.LastTransitionAt = rm.clock()
	rm.slices[sliceID] = st
	return st, nil
}

// MarkActive transitions sliceID into ResidencyStateActive, restoring it to traffic eligibility.
func (rm *ResidencyManager) MarkActive(sliceID, reason string) (ResidencySliceStatus, error) {
	rm.mu.Lock()
	defer rm.mu.Unlock()
	st, ok := rm.slices[sliceID]
	if !ok {
		return ResidencySliceStatus{}, fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	st.State = ResidencyStateActive
	st.SleepLevel = 0
	st.Reason = reason
	st.LastTransitionAt = rm.clock()
	rm.slices[sliceID] = st
	return st, nil
}

// MarkCold transitions sliceID into ResidencyStateCold (process unloaded / powered down).
func (rm *ResidencyManager) MarkCold(sliceID, reason string) (ResidencySliceStatus, error) {
	rm.mu.Lock()
	defer rm.mu.Unlock()
	st, ok := rm.slices[sliceID]
	if !ok {
		return ResidencySliceStatus{}, fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	st.State = ResidencyStateCold
	st.SleepLevel = 0
	st.Reason = reason
	st.LastTransitionAt = rm.clock()
	rm.slices[sliceID] = st
	return st, nil
}

// WaitForDrain polls inFlightFn(sliceID) until it reaches 0 or ctx is canceled/expired.
func (rm *ResidencyManager) WaitForDrain(ctx context.Context, sliceID string, inFlightFn func(string) int64) error {
	if _, ok := rm.State(sliceID); !ok {
		return fmt.Errorf("%w: %s", ErrUnknownResidencySlice, sliceID)
	}
	if inFlightFn == nil || inFlightFn(sliceID) <= 0 {
		return nil
	}
	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			if inFlightFn(sliceID) <= 0 {
				return nil
			}
		}
	}
}
