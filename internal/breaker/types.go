// SPDX-License-Identifier: Apache-2.0

// Package breaker implements the per-slice Zombie-GPU TTFT/TBT circuit breaker FSM,
// semantic SSE token frame classifier, remaining-budget upstream stream watchdog,
// and optional active synthetic decode prober.
package breaker

import (
	"context"
	"errors"
	"net/http"
	"time"
)

// Sentinel errors returned by breaker operations and stream watchdogs.
var (
	ErrUnknownSlice = errors.New("breaker: unknown slice")
	ErrTTFTTimeout  = errors.New("breaker: ttft timeout")
	ErrTBTStall     = errors.New("breaker: tbt zombie stall")
)

// State represents the lifecycle state of a single slice circuit breaker.
type State string

const (
	StateClosed   State = "CLOSED"
	StateOpen     State = "OPEN"
	StateHalfOpen State = "HALF_OPEN"
	StateDraining State = "DRAINING"
)

// OutcomeKind classifies the observed result of an upstream request or stream.
type OutcomeKind string

const (
	OutcomeSuccess        OutcomeKind = "success"
	OutcomeTransportError OutcomeKind = "transport_error"
	OutcomeHTTP5xx        OutcomeKind = "http_5xx"
	OutcomeTTFTZombie     OutcomeKind = "ttft_zombie"
	OutcomeTBTZombie      OutcomeKind = "tbt_zombie"
	OutcomeClientCanceled OutcomeKind = "client_canceled"
)

// RequestOutcome records one completed or failed upstream request against a slice.
type RequestOutcome struct {
	Kind       OutcomeKind
	StatusCode int
	TTFTMs     float64
	TBTMs      float64
	ObservedAt time.Time
}

// TelemetrySample conveys an out-of-band telemetry scrape observation for a slice.
type TelemetrySample struct {
	ScrapeOK       bool
	KVUsage        float64
	ActiveInFlight int64
	ScrapeSeq      uint64
	ObservedAt     time.Time
}

// SliceBreakerStatus is a value snapshot of one slice's circuit breaker state.
type SliceBreakerStatus struct {
	SliceID            string    `json:"slice_id"`
	State              State     `json:"state"`
	Degraded           bool      `json:"degraded"`
	Sleeping           bool      `json:"sleeping,omitempty"`
	EWMATTFTMs         float64   `json:"ewma_ttft_ms,omitempty"`
	BaselineTTFTMs     float64   `json:"baseline_ttft_ms,omitempty"`
	SlowBurnSamples    int       `json:"slow_burn_samples,omitempty"`
	ConsecutiveZombies int       `json:"consecutive_zombies"`
	Consecutive5xx     int       `json:"consecutive_5xx"`
	WindowZombies      int       `json:"window_zombies"`
	WindowOutcomes     int       `json:"window_outcomes"`
	TripCount          int       `json:"trip_count"`
	ConsecutiveTrips   int       `json:"consecutive_trips"`
	HalfOpenInFlight   int       `json:"half_open_in_flight"`
	HalfOpenSuccesses  int       `json:"half_open_successes"`
	LastTripReason     string    `json:"last_trip_reason,omitempty"`
	LastTransitionAt   time.Time `json:"last_transition_at"`
	OpenUntil          time.Time `json:"open_until,omitempty"`
}

// ProbeTarget configures the upstream endpoint metadata used for active synthetic
// half-open decode probes (max_tokens: 4) when HalfOpenProbe.Enabled is true.
type ProbeTarget struct {
	SliceID         string
	Endpoint        string
	UpstreamModelID string
	APIKeyEnv       string
	APIProtocols    []string
}

// SliceTopology associates a slice with its physical host node and GPU indices for
// eject_scope ("slice", "gpu", "node") isolation cascades.
type SliceTopology struct {
	SliceID    string
	NodeID     string
	GPUIndices []int
}

// BreakerController enforces per-slice Zombie-GPU TTFT/TBT circuit breaking with
// dual consecutive + sliding-window trip conditions and exponential cooldown backoff.
type BreakerController interface {
	Allow(sliceID string) (allowed bool, release func())
	RecordOutcome(sliceID string, outcome RequestOutcome)
	ObserveTelemetry(sliceID string, sample TelemetrySample)
	NotifyScrapeHealth(sliceID string, healthy bool)
	SetSliceSleeping(sliceID string, sleeping bool)
	SetOnTrip(fn func(sliceID string, reason string))
	ForceOpen(sliceID string, reason string) error
	ForceDrain(sliceID string, reason string) error
	Reset(sliceID string) error
	Status(sliceID string) (SliceBreakerStatus, bool)
	SnapshotAll() map[string]SliceBreakerStatus
	Start(ctx context.Context)
	Close() error
}

// Option customizes an FSMManager instance.
type Option func(*FSMManager)

// WithClock overrides the clock source used for cooldown, windowing, and lease expiry.
func WithClock(now func() time.Time) Option {
	return func(m *FSMManager) {
		if now != nil {
			m.now = now
		}
	}
}

// WithHTTPClient injects a custom HTTP client for active synthetic half-open probes.
// Redirect following is always disabled to prevent SSRF via 3xx responses.
func WithHTTPClient(client *http.Client) Option {
	return func(m *FSMManager) {
		if client != nil {
			copied := *client
			copied.CheckRedirect = blockRedirects
			m.httpClient = &copied
			m.ownsTransport = false
		}
	}
}

// WithProbeTargets registers upstream slice targets for active synthetic half-open
// decode probes. Slices without a registered target use passive single-flight probing.
func WithProbeTargets(targets map[string]ProbeTarget) Option {
	return func(m *FSMManager) {
		if len(targets) == 0 {
			return
		}
		if m.probeTargets == nil {
			m.probeTargets = make(map[string]ProbeTarget, len(targets))
		}
		for id, target := range targets {
			key := id
			if key == "" {
				key = target.SliceID
			}
			if key == "" {
				continue
			}
			target.SliceID = key
			m.probeTargets[key] = target
		}
	}
}

// WithProbeInterval overrides the background ticker interval for active half-open probes.
func WithProbeInterval(d time.Duration) Option {
	return func(m *FSMManager) {
		if d > 0 {
			m.probeInterval = d
		}
	}
}

// WithProbeLeaseTTL overrides the monotonic safety-net TTL for half-open probe leases.
func WithProbeLeaseTTL(d time.Duration) Option {
	return func(m *FSMManager) {
		if d > 0 {
			m.probeLeaseTTL = d
		}
	}
}

// WithSliceTopology registers node/GPU membership metadata for eject_scope ("gpu", "node") cascades.
func WithSliceTopology(topo map[string]SliceTopology) Option {
	return func(m *FSMManager) {
		if len(topo) == 0 {
			return
		}
		if m.topology == nil {
			m.topology = make(map[string]SliceTopology, len(topo))
		}
		for id, entry := range topo {
			key := id
			if key == "" {
				key = entry.SliceID
			}
			if key == "" {
				continue
			}
			entry.SliceID = key
			if len(entry.GPUIndices) > 0 {
				cp := make([]int, len(entry.GPUIndices))
				copy(cp, entry.GPUIndices)
				entry.GPUIndices = cp
			}
			m.topology[key] = entry
		}
	}
}

// SSEFrameKind classifies an incremental SSE payload line for TTFT/TBT watchdog transitions.
type SSEFrameKind uint8

const (
	// SSEFrameIgnore covers comments (: ping), blank lines, empty delta:{}, and role-only frames.
	SSEFrameIgnore SSEFrameKind = iota
	// SSEFrameSemanticToken covers non-empty content, reasoning/thinking, tool_calls, text, or Anthropic content_block_delta.
	SSEFrameSemanticToken
	// SSEFrameTerminal covers non-empty finish_reason, Anthropic message_stop, or data: [DONE].
	SSEFrameTerminal
)

// String returns a human-readable label for k.
func (k SSEFrameKind) String() string {
	switch k {
	case SSEFrameIgnore:
		return "ignore"
	case SSEFrameSemanticToken:
		return "semantic_token"
	case SSEFrameTerminal:
		return "terminal"
	default:
		return "unknown"
	}
}

// StreamPhase tracks the current streaming timeout phase of StreamBudgetWatchdog.
type StreamPhase uint8

const (
	// PhaseTTFT waits for the first semantic SSE token under TTFTTimeout.
	PhaseTTFT StreamPhase = iota
	// PhaseTBT waits for each subsequent semantic SSE token under TBTTimeout.
	PhaseTBT
	// PhaseTerminal indicates a terminal frame was observed and the watchdog is disarmed.
	PhaseTerminal
)

// String returns a human-readable label for p.
func (p StreamPhase) String() string {
	switch p {
	case PhaseTTFT:
		return "ttft"
	case PhaseTBT:
		return "tbt"
	case PhaseTerminal:
		return "terminal"
	default:
		return "unknown"
	}
}
