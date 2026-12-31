// SPDX-License-Identifier: Apache-2.0

// Package doctor implements deterministic pre-flight diagnostics (MESH-DOC-01..08)
// covering physical mesh guards, bind isolation, Tailscale/private network posture,
// auth and secret hygiene, process file descriptor limits, zero-redirect upstream
// health and Prometheus scrape probes, and surgical canary readiness.
package doctor

import (
	"fmt"
	"net/http"
	"strings"
	"time"
)

// CheckStatus represents the outcome of an individual diagnostic check or overall report.
type CheckStatus string

const (
	StatusPass CheckStatus = "PASS"
	StatusWarn CheckStatus = "WARN"
	StatusFail CheckStatus = "FAIL"
)

// MockProfile selects a deterministic simulated host/network environment for offline
// Gate-1 doctor execution without live silicon or Tailscale daemons.
type MockProfile string

const (
	MockNone                MockProfile = ""
	MockTailscaleHealthy    MockProfile = "tailscale_healthy"
	MockTailscaleDown       MockProfile = "tailscale_down"
	MockPublicBindViolation MockProfile = "public_bind_violation"
	MockZombieSliceDegraded MockProfile = "zombie_slice_degraded"
	MockMixed3VendorHealthy MockProfile = "mixed_3vendor_healthy"
)

// Canonical MESH-DOC-01..08 diagnostic identifiers and probe defaults.
const (
	CheckIDConfigGuards = "MESH-DOC-01"
	CheckIDBindSecurity = "MESH-DOC-02"
	CheckIDNetworkPost  = "MESH-DOC-03"
	CheckIDAuthSecrets  = "MESH-DOC-04" //nolint:gosec // Diagnostic check identifier, not a credential.
	CheckIDFileDescr    = "MESH-DOC-05"
	CheckIDSliceHealth  = "MESH-DOC-06"
	CheckIDSliceMetrics = "MESH-DOC-07"
	CheckIDCanaryPatch  = "MESH-DOC-08"

	defaultProbeTimeout  = 3 * time.Second
	maxHealthProbeBytes  = 64 * 1024
	minRecommendedNoFile = uint64(4096)
)

// NormalizeMockProfile maps canonical snake_case and kebab-case aliases
// (e.g. "tailnet-healthy", "public-bind-unsafe", "zombie-endpoint", "mixed-vendor-lab")
// to a canonical MockProfile, returning an error on unknown profiles.
func NormalizeMockProfile(raw string) (MockProfile, error) {
	key := strings.ToLower(strings.TrimSpace(raw))
	switch key {
	case "":
		return MockNone, nil
	case "tailscale_healthy", "tailscale-healthy", "tailnet-healthy", "tailnet_healthy":
		return MockTailscaleHealthy, nil
	case "tailscale_down", "tailscale-down", "tailnet-down", "tailnet_down":
		return MockTailscaleDown, nil
	case "public_bind_violation", "public-bind-violation", "public-bind-unsafe", "public_bind_unsafe":
		return MockPublicBindViolation, nil
	case "zombie_slice_degraded", "zombie-slice-degraded", "zombie-endpoint", "zombie_endpoint":
		return MockZombieSliceDegraded, nil
	case "mixed_3vendor_healthy", "mixed-3vendor-healthy", "mixed-vendor-lab", "mixed_vendor_lab":
		return MockMixed3VendorHealthy, nil
	default:
		return MockNone, fmt.Errorf(
			"unknown doctor mock profile %q (supported: %s, %s, %s, %s, %s)",
			raw,
			MockTailscaleHealthy,
			MockTailscaleDown,
			MockPublicBindViolation,
			MockZombieSliceDegraded,
			MockMixed3VendorHealthy,
		)
	}
}

// DoctorCheck records the deterministic outcome of a single MESH-DOC-01..08 check.
type DoctorCheck struct {
	CheckID     string      `json:"check_id"` // MESH-DOC-01 .. MESH-DOC-08
	Name        string      `json:"name"`
	Status      CheckStatus `json:"status"`
	Detail      string      `json:"detail"`
	Remediation string      `json:"remediation,omitempty"`
}

// DoctorReport aggregates all MESH-DOC-01..08 diagnostic checks for a live or mock run.
type DoctorReport struct {
	Mode          string        `json:"mode"` // "live" | "mock"
	MockProfile   MockProfile   `json:"mock_profile,omitempty"`
	MeshName      string        `json:"mesh_name,omitempty"`
	OverallStatus CheckStatus   `json:"overall_status"`
	GeneratedAt   time.Time     `json:"generated_at"`
	Checks        []DoctorCheck `json:"checks"`
}

// Options configures doctor diagnostic execution, mock simulation, double-lock state,
// bounded HTTP probing, and runtime environment variable inspection.
type Options struct {
	MockEnv         MockProfile
	AllowPublicFlag bool
	ProbeTimeout    time.Duration
	HTTPClient      *http.Client
	EnvLookup       func(string) (string, bool)
}
