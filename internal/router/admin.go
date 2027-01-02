// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

const (
	defaultSliceDrainTimeoutMs = 30000
	maxSliceDrainTimeoutMs     = 300000
)

type adminReasonRequest struct {
	Reason string `json:"reason"`
}

type adminSliceDrainRequest struct {
	TimeoutMs int    `json:"timeout_ms"`
	Wait      *bool  `json:"wait"`
	Reason    string `json:"reason"`
}

type adminSliceSleepRequest struct {
	Level  int    `json:"level"`
	Reason string `json:"reason"`
}

type adminSliceWakeRequest struct {
	Ready  *bool  `json:"ready"`
	Reason string `json:"reason"`
}

type adminRecoveryFailoverRequest struct {
	ModelID    string               `json:"model_id"`
	TargetRole planner.RecoveryRole `json:"target_role"`
	Reason     string               `json:"reason"`
}

type adminRecoveryFailbackRequest struct {
	ModelID string `json:"model_id"`
	Reason  string `json:"reason"`
}

type adminStateResponse struct {
	MeshName           string                                    `json:"mesh_name"`
	ClusterID          string                                    `json:"cluster_id"`
	MeshConfigSHA256   string                                    `json:"mesh_config_sha256"`
	ExposeDebugHeaders bool                                      `json:"expose_debug_headers"`
	OperationalState   OperationalState                          `json:"operational_state"`
	Draining           bool                                      `json:"draining"`
	ReloadCount        int64                                     `json:"reload_count"`
	Stats              ProxyStats                                `json:"stats"`
	PrefixCacheBlocks  int                                       `json:"prefix_cache_blocks"`
	Slices             map[string]telemetry.SliceMetricsSnapshot `json:"slices"`
	Breakers           map[string]breaker.SliceBreakerStatus     `json:"breakers"`
	Canaries           map[string]canary.ExperimentStatus        `json:"canaries"`
	Residency          map[string]ResidencySliceStatus           `json:"residency"`
	Recovery           *recovery.RecoveryStatusSnapshot          `json:"recovery,omitempty"`
	TimestampUTC       string                                    `json:"timestamp_utc"`
}

func (rt *meshRouter) buildAdminMux() *http.ServeMux {
	mux := http.NewServeMux()

	// Liveness and readiness probes remain accessible for container/process healthchecks.
	mux.HandleFunc("GET /healthz", rt.handleHealthz)
	mux.HandleFunc("GET /readyz", rt.handleReadyz)

	// Observability endpoints guarded by requireAdminAuth whenever admin auth is configured
	// (or fail-closed if admin plane is exposed beyond loopback without auth).
	mux.HandleFunc("GET /metrics", rt.requireAdminAuth(rt.handleAdminMetrics))
	mux.HandleFunc("GET /admin/v1/state", rt.requireAdminAuth(rt.handleAdminState))

	// Mutating admin endpoints: strictly guarded by constant-time AdminAPIKeyEnv auth (FOUNDER LOCK #2b).
	mux.HandleFunc("POST /admin/v1/drain", rt.requireAdminAuth(rt.handleAdminDrain))
	mux.HandleFunc("POST /admin/v1/reload", rt.requireAdminAuth(rt.handleAdminReload))
	mux.HandleFunc("POST /admin/v1/breaker/{id}/open", rt.requireAdminAuth(rt.handleAdminBreakerOpen))
	mux.HandleFunc("POST /admin/v1/breaker/{id}/drain", rt.requireAdminAuth(rt.handleAdminBreakerDrain))
	mux.HandleFunc("POST /admin/v1/breaker/{id}/reset", rt.requireAdminAuth(rt.handleAdminBreakerReset))
	mux.HandleFunc("POST /admin/v1/canary/{id}/rollback", rt.requireAdminAuth(rt.handleAdminCanaryRollback))
	mux.HandleFunc("POST /admin/v1/canary/{id}/resume", rt.requireAdminAuth(rt.handleAdminCanaryResume))

	// Per-slice GPU residency (vMotion drain / sleep / wake) endpoints.
	mux.HandleFunc("GET /admin/v1/slice/{id}/status", rt.requireAdminAuth(rt.handleAdminSliceStatus))
	mux.HandleFunc("POST /admin/v1/slice/{id}/drain", rt.requireAdminAuth(rt.handleAdminSliceDrain))
	mux.HandleFunc("POST /admin/v1/slice/{id}/sleep", rt.requireAdminAuth(rt.handleAdminSliceSleep))
	mux.HandleFunc("POST /admin/v1/slice/{id}/wake", rt.requireAdminAuth(rt.handleAdminSliceWake))

	// Live Recovery (tiered failover, failback, and Golden Vault rollback) endpoints.
	mux.HandleFunc("GET /admin/v1/recovery/status", rt.requireAdminAuth(rt.handleAdminRecoveryStatus))
	mux.HandleFunc("POST /admin/v1/recovery/failover", rt.requireAdminAuth(rt.handleAdminRecoveryFailover))
	mux.HandleFunc("POST /admin/v1/recovery/failback", rt.requireAdminAuth(rt.handleAdminRecoveryFailback))
	mux.HandleFunc("POST /admin/v1/recovery/rollback", rt.requireAdminAuth(rt.handleAdminRecoveryRollback))

	return mux
}

func adminAuthEnvName(cfg *planner.MeshConfig) string {
	if cfg == nil || cfg.Network.Auth == nil {
		return ""
	}
	if cfg.Network.Auth.AdminAPIKeyEnv != "" {
		return cfg.Network.Auth.AdminAPIKeyEnv
	}
	return cfg.Network.Auth.AdminBearerEnv
}

func isNonLoopbackAdmin(cfg *planner.MeshConfig) bool {
	if cfg == nil {
		return false
	}
	if cfg.Network.AllowPrivateAdmin || cfg.Network.AllowPublicAdmin {
		return true
	}
	raw := strings.TrimSpace(cfg.Network.ListenAdmin)
	if raw == "" {
		return false
	}
	cls, err := planner.ClassifyListenAddr(raw)
	if err != nil {
		// Unparseable listen_admin fails closed.
		return true
	}
	return cls.Class != planner.AddrClassLoopback
}

// requireAdminAuth enforces constant-time SHA-256 + crypto/subtle token verification.
// When admin auth env is configured, all guarded routes require valid credentials.
// When listen_admin is non-loopback (or allow_private_admin / allow_public_admin is true)
// without any admin auth env configured, this fails closed (HTTP 401) instead of fail-open.
func (rt *meshRouter) requireAdminAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		snap := rt.snap.Load()
		var cfg *planner.MeshConfig
		if snap != nil {
			cfg = snap.cfg
		}

		envName := adminAuthEnvName(cfg)
		if envName == "" {
			if isNonLoopbackAdmin(cfg) {
				writeJSONError(w, http.StatusUnauthorized, "authentication_error",
					"admin_auth_required", "non-loopback admin plane requires configured admin_api_key_env or admin_bearer_env")
				return
			}
			next(w, r)
			return
		}

		expected, ok := rt.envLookup(envName)
		if !ok || len(expected) == 0 {
			// Fail closed when auth env var is configured but unset or empty.
			writeJSONError(w, http.StatusUnauthorized, "authentication_error",
				"admin_auth_unconfigured", "configured admin API key environment variable is unset or empty")
			return
		}

		provided := extractAdminToken(r)
		if !constantTimeTokenEqual(provided, expected) {
			writeJSONError(w, http.StatusUnauthorized, "authentication_error",
				"invalid_admin_api_key", "missing or invalid admin API key")
			return
		}

		next(w, r)
	}
}

func (rt *meshRouter) authorizeDataPlaneWithSnap(w http.ResponseWriter, r *http.Request, snap *routingSnapshot) bool {
	if snap == nil || snap.cfg == nil || snap.cfg.Network.Auth == nil || snap.cfg.Network.Auth.DataPlaneBearerEnv == "" {
		return true
	}

	expected, ok := rt.envLookup(snap.cfg.Network.Auth.DataPlaneBearerEnv)
	if !ok || len(expected) == 0 {
		writeJSONError(w, http.StatusUnauthorized, "authentication_error",
			"data_plane_auth_unconfigured", "configured data-plane bearer token is unset or empty")
		return false
	}

	provided := extractBearerToken(r.Header.Get("Authorization"))
	if provided == "" && strings.HasPrefix(r.URL.Path, "/v1/messages") {
		provided = strings.TrimSpace(r.Header.Get("x-api-key"))
	}
	if !constantTimeTokenEqual(provided, expected) {
		writeJSONError(w, http.StatusUnauthorized, "authentication_error",
			"invalid_bearer_token", "missing or invalid API key / bearer token")
		return false
	}
	return true
}

func extractAdminToken(r *http.Request) string {
	if key := strings.TrimSpace(r.Header.Get(HeaderAdminAPIKey)); key != "" {
		return key
	}
	return extractBearerToken(r.Header.Get("Authorization"))
}

func extractBearerToken(authHeader string) string {
	trimmed := strings.TrimSpace(authHeader)
	if len(trimmed) < 7 {
		return ""
	}
	if !strings.EqualFold(trimmed[:7], "Bearer ") {
		return ""
	}
	return strings.TrimSpace(trimmed[7:])
}

// constantTimeTokenEqual verifies non-empty provided and expected tokens via
// SHA-256 digesting and crypto/subtle.ConstantTimeCompare to eliminate length
// and byte-prefix timing leaks.
func constantTimeTokenEqual(provided, expected string) bool {
	if len(expected) == 0 || len(provided) == 0 {
		return false
	}
	hProvided := sha256.Sum256([]byte(provided))
	hExpected := sha256.Sum256([]byte(expected))
	return subtle.ConstantTimeCompare(hProvided[:], hExpected[:]) == 1
}

func (rt *meshRouter) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	snap := rt.snap.Load()
	state := rt.operationalStateWithSnap(snap)
	if snap.exposeDebugHeaders() {
		w.Header().Set(HeaderMeshState, strings.ToLower(string(state)))
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"status":            "ok",
		"mesh_name":         snap.cfg.Metadata.Name,
		"operational_state": state,
	})
}

func (rt *meshRouter) handleReadyz(w http.ResponseWriter, _ *http.Request) {
	snap := rt.snap.Load()
	state := rt.operationalStateWithSnap(snap)
	if snap.exposeDebugHeaders() {
		w.Header().Set(HeaderMeshState, strings.ToLower(string(state)))
	}
	if state == OpStateSteady || state == OpStateDegraded {
		writeJSONResponse(w, http.StatusOK, map[string]any{
			"ready":             true,
			"mesh_name":         snap.cfg.Metadata.Name,
			"operational_state": state,
		})
		return
	}

	w.Header().Set("Retry-After", "2")
	writeJSONResponse(w, http.StatusServiceUnavailable, map[string]any{
		"ready":             false,
		"mesh_name":         snap.cfg.Metadata.Name,
		"operational_state": state,
	})
}

func (rt *meshRouter) handleAdminState(w http.ResponseWriter, _ *http.Request) {
	snap := rt.snap.Load()
	slicesSnap := map[string]telemetry.SliceMetricsSnapshot{}
	if rt.metrics != nil {
		slicesSnap = rt.metrics.SnapshotAll()
	}
	breakersSnap := map[string]breaker.SliceBreakerStatus{}
	if rt.breakers != nil {
		breakersSnap = rt.breakers.SnapshotAll()
	}
	canariesSnap := map[string]canary.ExperimentStatus{}
	if rt.canaries != nil {
		canariesSnap = rt.canaries.SnapshotAll()
	}
	residencySnap := map[string]ResidencySliceStatus{}
	if rt.residency != nil {
		residencySnap = rt.residency.SnapshotAll()
	}
	prefixBlocks := 0
	if rt.prefix != nil {
		prefixBlocks = rt.prefix.Size()
	}

	var recoverySnap *recovery.RecoveryStatusSnapshot
	if rt.recovery != nil {
		rs := rt.recovery.StatusSnapshot(snap.meshConfigSHA256)
		recoverySnap = &rs
	}

	resp := adminStateResponse{
		MeshName:           snap.cfg.Metadata.Name,
		ClusterID:          snap.cfg.Metadata.ClusterID,
		MeshConfigSHA256:   snap.meshConfigSHA256,
		ExposeDebugHeaders: snap.exposeDebugHeaders(),
		OperationalState:   rt.operationalStateWithSnap(snap),
		Draining:           rt.IsDraining(),
		ReloadCount:        rt.reloadCount.Load(),
		Stats:              rt.Stats(),
		PrefixCacheBlocks:  prefixBlocks,
		Slices:             slicesSnap,
		Breakers:           breakersSnap,
		Canaries:           canariesSnap,
		Residency:          residencySnap,
		Recovery:           recoverySnap,
		TimestampUTC:       rt.clock().UTC().Format(time.RFC3339),
	}
	writeJSONResponse(w, http.StatusOK, resp)
}

func (rt *meshRouter) handleAdminReload(w http.ResponseWriter, r *http.Request) {
	var body []byte
	if r.Body != nil {
		limited := http.MaxBytesReader(w, r.Body, planner.MaxConfigFileBytes)
		var readErr error
		body, readErr = io.ReadAll(limited)
		if readErr != nil {
			var maxErr *http.MaxBytesError
			if errors.As(readErr, &maxErr) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "invalid_request_error",
					"config_too_large", "reload config payload exceeds maximum allowed size")
				return
			}
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
				"invalid_reload_body", fmt.Sprintf("failed to read reload payload: %v", readErr))
			return
		}
	}

	var (
		newCfg *planner.MeshConfig
		err    error
	)
	if len(bytes.TrimSpace(body)) > 0 {
		newCfg, err = planner.ParseConfig(body)
	} else if rt.configPath != "" {
		newCfg, err = planner.LoadConfigWithFragments(rt.configPath, rt.nodeFragments)
	} else {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
			"reload_source_missing", "provide mesh.yaml in request body or start serve with --mesh <path>")
		return
	}
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
			"invalid_reload_config", err.Error())
		return
	}

	if err := rt.Reload(newCfg); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
			"reload_validation_failed", err.Error())
		return
	}

	curSnap := rt.snap.Load()
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"status":             "reloaded",
		"reload_count":       rt.reloadCount.Load(),
		"mesh_name":          curSnap.cfg.Metadata.Name,
		"cluster_id":         curSnap.cfg.Metadata.ClusterID,
		"mesh_config_sha256": curSnap.meshConfigSHA256,
		"slices":             len(curSnap.allSliceIDs),
	})
}

func (rt *meshRouter) handleAdminMetrics(w http.ResponseWriter, _ *http.Request) {
	snap := rt.snap.Load()
	stats := rt.Stats()
	opState := rt.operationalStateWithSnap(snap)
	prefixBlocks := 0
	if rt.prefix != nil {
		prefixBlocks = rt.prefix.Size()
	}

	var b strings.Builder
	b.Grow(2048)

	b.WriteString("# HELP magic_box_mesh_requests_total Total inference requests received by the router.\n")
	b.WriteString("# TYPE magic_box_mesh_requests_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_requests_total %d\n", stats.TotalRequests)

	b.WriteString("# HELP magic_box_mesh_active_streams Currently active committed proxy streams.\n")
	b.WriteString("# TYPE magic_box_mesh_active_streams gauge\n")
	fmt.Fprintf(&b, "magic_box_mesh_active_streams %d\n", stats.ActiveStreams)

	b.WriteString("# HELP magic_box_mesh_pre_first_byte_retries_total Safe pre-commit upstream retries.\n")
	b.WriteString("# TYPE magic_box_mesh_pre_first_byte_retries_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_pre_first_byte_retries_total %d\n", stats.PreFirstByteRetries)

	b.WriteString("# HELP magic_box_mesh_post_first_byte_aborts_total Streams aborted after commit.\n")
	b.WriteString("# TYPE magic_box_mesh_post_first_byte_aborts_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_post_first_byte_aborts_total %d\n", stats.PostFirstByteAborts)

	b.WriteString("# HELP magic_box_mesh_client_cancellations_total Requests canceled by downstream clients.\n")
	b.WriteString("# TYPE magic_box_mesh_client_cancellations_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_client_cancellations_total %d\n", stats.ClientCancellations)

	b.WriteString("# HELP magic_box_mesh_rejected_503_total Requests rejected with HTTP 503.\n")
	b.WriteString("# TYPE magic_box_mesh_rejected_503_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_rejected_503_total %d\n", stats.Rejected503)

	b.WriteString("# HELP magic_box_mesh_rejected_429_total Requests rejected with HTTP 429 due to slice saturation.\n")
	b.WriteString("# TYPE magic_box_mesh_rejected_429_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_rejected_429_total %d\n", stats.Rejected429)

	b.WriteString("# HELP magic_box_mesh_rejected_413_total Requests rejected with HTTP 413.\n")
	b.WriteString("# TYPE magic_box_mesh_rejected_413_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_rejected_413_total %d\n", stats.Rejected413)

	b.WriteString("# HELP magic_box_mesh_model_fallbacks_total Requests transparently rerouted to a configured fallback model.\n")
	b.WriteString("# TYPE magic_box_mesh_model_fallbacks_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_model_fallbacks_total %d\n", stats.ModelFallbacks)

	b.WriteString("# HELP magic_box_mesh_priority_shed_429_total Requests shed with HTTP 429 by SLA priority lane.\n")
	b.WriteString("# TYPE magic_box_mesh_priority_shed_429_total counter\n")
	for _, lane := range []planner.SLATier{planner.SLARealtime, planner.SLAStandard, planner.SLABatch} {
		cnt := stats.PriorityShed429[string(lane)]
		fmt.Fprintf(&b, "magic_box_mesh_priority_shed_429_total{lane=\"%s\"} %d\n", escapePromLabel(string(lane)), cnt)
	}

	b.WriteString("# HELP magic_box_mesh_config_reloads_total Total successful zero-downtime configuration reloads.\n")
	b.WriteString("# TYPE magic_box_mesh_config_reloads_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_config_reloads_total %d\n", rt.reloadCount.Load())

	b.WriteString("# HELP magic_box_mesh_prefix_cache_blocks Cached KV prefix block entries.\n")
	b.WriteString("# TYPE magic_box_mesh_prefix_cache_blocks gauge\n")
	fmt.Fprintf(&b, "magic_box_mesh_prefix_cache_blocks %d\n", prefixBlocks)

	b.WriteString("# HELP magic_box_mesh_operational_state Active router operational state indicator.\n")
	b.WriteString("# TYPE magic_box_mesh_operational_state gauge\n")
	allStates := []OperationalState{OpStateLoading, OpStateEmpty, OpStateDegraded, OpStateSteady, OpStateDraining}
	for _, st := range allStates {
		val := 0
		if st == opState {
			val = 1
		}
		fmt.Fprintf(&b, "magic_box_mesh_operational_state{state=%q} %d\n", string(st), val)
	}

	if rt.metrics != nil {
		snaps := rt.metrics.SnapshotAll()
		ids := make([]string, 0, len(snaps))
		for id := range snaps {
			ids = append(ids, id)
		}
		slices.Sort(ids)
		if len(ids) > 0 {
			b.WriteString("# HELP magic_box_mesh_slice_in_flight Local proxy in-flight requests per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_in_flight gauge\n")
			for _, id := range ids {
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_slice_in_flight{slice_id=\"%s\"} %d\n", esc, rt.metrics.LocalInFlight(id))
			}

			b.WriteString("# HELP magic_box_mesh_slice_prefill_tokens_in_flight Local proxy prefill tokens in flight per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_prefill_tokens_in_flight gauge\n")
			for _, id := range ids {
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_slice_prefill_tokens_in_flight{slice_id=\"%s\"} %d\n", esc, rt.metrics.LocalPrefillTokensInFlight(id))
			}

			b.WriteString("# HELP magic_box_mesh_slice_kv_usage Observed KV cache utilization ratio per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_kv_usage gauge\n")
			for _, id := range ids {
				slSnap := snaps[id]
				if slSnap.HasKVUsage && isFinite(slSnap.KVUsage) {
					esc := escapePromLabel(id)
					fmt.Fprintf(&b, "magic_box_mesh_slice_kv_usage{slice_id=\"%s\"} %s\n",
						esc, strconv.FormatFloat(slSnap.KVUsage, 'f', 6, 64))
				}
			}
		}
	}

	if rt.breakers != nil {
		bSnaps := rt.breakers.SnapshotAll()
		ids := make([]string, 0, len(bSnaps))
		for id := range bSnaps {
			ids = append(ids, id)
		}
		slices.Sort(ids)
		if len(ids) > 0 {
			b.WriteString("# HELP magic_box_mesh_slice_breaker_trips_total Monotonic cumulative circuit breaker trips per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_breaker_trips_total counter\n")
			for _, id := range ids {
				st := bSnaps[id]
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_slice_breaker_trips_total{slice_id=\"%s\"} %d\n",
					esc, st.TripCount)
			}

			b.WriteString("# HELP magic_box_mesh_slice_breaker_state Current circuit breaker state indicator per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_breaker_state gauge\n")
			breakerStates := []breaker.State{breaker.StateClosed, breaker.StateOpen, breaker.StateHalfOpen, breaker.StateDraining}
			for _, id := range ids {
				st := bSnaps[id]
				esc := escapePromLabel(id)
				for _, bs := range breakerStates {
					val := 0
					if st.State == bs {
						val = 1
					}
					fmt.Fprintf(&b, "magic_box_mesh_slice_breaker_state{slice_id=\"%s\",state=\"%s\"} %d\n",
						esc, escapePromLabel(string(bs)), val)
				}
			}
		}
	}

	if rt.residency != nil {
		rSnaps := rt.residency.SnapshotAll()
		ids := make([]string, 0, len(rSnaps))
		for id := range rSnaps {
			ids = append(ids, id)
		}
		slices.Sort(ids)
		if len(ids) > 0 {
			b.WriteString("# HELP magic_box_mesh_slice_residency_state Current GPU residency state indicator per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_residency_state gauge\n")
			for _, id := range ids {
				st := rSnaps[id]
				esc := escapePromLabel(id)
				for _, rs := range AllResidencyStates {
					val := 0
					if st.State == rs {
						val = 1
					}
					fmt.Fprintf(&b, "magic_box_mesh_slice_residency_state{slice_id=\"%s\",state=\"%s\"} %d\n",
						esc, escapePromLabel(string(rs)), val)
				}
			}
		}
	}

	if rt.canaries != nil {
		cSnaps := rt.canaries.SnapshotAll()
		ids := make([]string, 0, len(cSnaps))
		for id := range cSnaps {
			ids = append(ids, id)
		}
		slices.Sort(ids)
		if len(ids) > 0 {
			b.WriteString("# HELP magic_box_mesh_canary_shadow_dispatched_total Shadow requests dispatched.\n")
			b.WriteString("# TYPE magic_box_mesh_canary_shadow_dispatched_total counter\n")
			for _, id := range ids {
				st := cSnaps[id]
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_canary_shadow_dispatched_total{experiment_id=\"%s\"} %d\n",
					esc, st.ShadowDispatched)
			}

			b.WriteString("# HELP magic_box_mesh_canary_shadow_dropped_total Shadow requests dropped.\n")
			b.WriteString("# TYPE magic_box_mesh_canary_shadow_dropped_total counter\n")
			for _, id := range ids {
				st := cSnaps[id]
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_canary_shadow_dropped_total{experiment_id=\"%s\"} %d\n",
					esc, st.ShadowDropped)
			}

			b.WriteString("# HELP magic_box_mesh_canary_shadow_panics_total Recovered panics inside async shadow workers.\n")
			b.WriteString("# TYPE magic_box_mesh_canary_shadow_panics_total counter\n")
			for _, id := range ids {
				st := cSnaps[id]
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_canary_shadow_panics_total{experiment_id=\"%s\"} %d\n",
					esc, st.ShadowPanics)
			}

			b.WriteString("# HELP magic_box_mesh_canary_state Current canary experiment state indicator.\n")
			b.WriteString("# TYPE magic_box_mesh_canary_state gauge\n")
			canaryStates := []canary.ExperimentState{canary.StateInactive, canary.StateActive, canary.StateRolledBack}
			for _, id := range ids {
				st := cSnaps[id]
				esc := escapePromLabel(id)
				for _, cs := range canaryStates {
					val := 0
					if st.State == cs {
						val = 1
					}
					fmt.Fprintf(&b, "magic_box_mesh_canary_state{experiment_id=\"%s\",state=\"%s\"} %d\n",
						esc, escapePromLabel(string(cs)), val)
				}
			}
		}
	}

	if rt.recovery != nil {
		recMetrics := rt.recovery.MetricsSnapshot()
		b.WriteString("# HELP magic_box_mesh_recovery_rollbacks_total Total verified Golden Vault rollbacks applied.\n")
		b.WriteString("# TYPE magic_box_mesh_recovery_rollbacks_total counter\n")
		fmt.Fprintf(&b, "magic_box_mesh_recovery_rollbacks_total %d\n", recMetrics.RollbackCount)

		if len(recMetrics.Failovers) > 0 {
			b.WriteString("# HELP magic_box_mesh_recovery_failovers_total Total live recovery tier failover and failback transitions.\n")
			b.WriteString("# TYPE magic_box_mesh_recovery_failovers_total counter\n")
			for _, sample := range recMetrics.Failovers {
				fmt.Fprintf(&b, "magic_box_mesh_recovery_failovers_total{model=\"%s\",from_role=\"%s\",to_role=\"%s\"} %d\n",
					escapePromLabel(sample.ModelID),
					escapePromLabel(string(sample.FromRole)),
					escapePromLabel(string(sample.ToRole)),
					sample.Count,
				)
			}
		}

		if len(recMetrics.ActiveTiers) > 0 {
			b.WriteString("# HELP magic_box_mesh_recovery_active_tier Active live recovery tier indicator per model.\n")
			b.WriteString("# TYPE magic_box_mesh_recovery_active_tier gauge\n")
			for _, mt := range recMetrics.ActiveTiers {
				escModel := escapePromLabel(mt.ModelID)
				for _, role := range recovery.RecoveryTierOrder {
					val := 0
					if mt.ActiveTier == role {
						val = 1
					}
					fmt.Fprintf(&b, "magic_box_mesh_recovery_active_tier{model=\"%s\",role=\"%s\"} %d\n",
						escModel, escapePromLabel(string(role)), val)
				}
			}
		}
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, b.String())
}

func (rt *meshRouter) handleAdminDrain(w http.ResponseWriter, _ *http.Request) {
	rt.BeginDrain()
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"status":            "draining",
		"operational_state": rt.OperationalState(),
	})
}

func (rt *meshRouter) handleAdminBreakerOpen(w http.ResponseWriter, r *http.Request) {
	if rt.breakers == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"breaker_unavailable", "circuit breaker controller is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))
	reason := parseOptionalReason(w, r, "admin force open")
	if err := rt.breakers.ForceOpen(sliceID, reason); err != nil {
		if errors.Is(err, breaker.ErrUnknownSlice) {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice", err.Error())
			return
		}
		writeJSONError(w, http.StatusInternalServerError, "internal_error", "breaker_error", err.Error())
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id": sliceID,
		"action":   "open",
		"reason":   reason,
	})
}

func (rt *meshRouter) handleAdminBreakerDrain(w http.ResponseWriter, r *http.Request) {
	if rt.breakers == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"breaker_unavailable", "circuit breaker controller is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))
	reason := parseOptionalReason(w, r, "admin force drain")
	if err := rt.breakers.ForceDrain(sliceID, reason); err != nil {
		if errors.Is(err, breaker.ErrUnknownSlice) {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice", err.Error())
			return
		}
		writeJSONError(w, http.StatusInternalServerError, "internal_error", "breaker_error", err.Error())
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id": sliceID,
		"action":   "drain",
		"reason":   reason,
	})
}

func (rt *meshRouter) handleAdminBreakerReset(w http.ResponseWriter, r *http.Request) {
	if rt.breakers == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"breaker_unavailable", "circuit breaker controller is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))
	if err := rt.breakers.Reset(sliceID); err != nil {
		if errors.Is(err, breaker.ErrUnknownSlice) {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice", err.Error())
			return
		}
		writeJSONError(w, http.StatusInternalServerError, "internal_error", "breaker_error", err.Error())
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id": sliceID,
		"action":   "reset",
	})
}

func (rt *meshRouter) handleAdminCanaryRollback(w http.ResponseWriter, r *http.Request) {
	if rt.canaries == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"canary_unavailable", "canary controller is not configured")
		return
	}
	expID := strings.TrimSpace(r.PathValue("id"))
	reason := parseOptionalReason(w, r, "admin manual rollback")
	if err := rt.canaries.TriggerRollback(expID, reason); err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "not found") {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_experiment", err.Error())
			return
		}
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "canary_error", err.Error())
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"experiment_id": expID,
		"action":        "rollback",
		"reason":        reason,
	})
}

func (rt *meshRouter) handleAdminCanaryResume(w http.ResponseWriter, r *http.Request) {
	if rt.canaries == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"canary_unavailable", "canary controller is not configured")
		return
	}
	expID := strings.TrimSpace(r.PathValue("id"))
	if err := rt.canaries.Resume(expID); err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "not found") {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_experiment", err.Error())
			return
		}
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "canary_error", err.Error())
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"experiment_id": expID,
		"action":        "resume",
	})
}

func (rt *meshRouter) handleAdminSliceStatus(w http.ResponseWriter, r *http.Request) {
	if rt.residency == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"residency_unavailable", "residency manager is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))
	st, ok := rt.residency.Snapshot(sliceID)
	if !ok {
		writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice",
			fmt.Sprintf("unknown slice %q", sliceID))
		return
	}

	var localInFlight, prefillTokens int64
	if rt.metrics != nil {
		localInFlight = rt.metrics.LocalInFlight(sliceID)
		prefillTokens = rt.metrics.LocalPrefillTokensInFlight(sliceID)
	}
	var breakerState breaker.State
	if rt.breakers != nil {
		if bSt, bOK := rt.breakers.Status(sliceID); bOK {
			breakerState = bSt.State
		}
	}

	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id":                       st.SliceID,
		"state":                          st.State,
		"sleep_level":                    st.SleepLevel,
		"reason":                         st.Reason,
		"last_transition_at":             st.LastTransitionAt,
		"local_in_flight":                localInFlight,
		"local_prefill_tokens_in_flight": prefillTokens,
		"breaker_state":                  breakerState,
	})
}

func (rt *meshRouter) handleAdminSliceDrain(w http.ResponseWriter, r *http.Request) {
	if rt.residency == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"residency_unavailable", "residency manager is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))

	var payload adminSliceDrainRequest
	if err := readOptionalJSONBody(w, r, &payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
		return
	}

	reason := strings.TrimSpace(payload.Reason)
	if reason == "" {
		reason = "admin slice drain"
	}
	wait := true
	if payload.Wait != nil {
		wait = *payload.Wait
	}
	timeoutMs := payload.TimeoutMs
	if timeoutMs <= 0 {
		timeoutMs = defaultSliceDrainTimeoutMs
	}
	if timeoutMs > maxSliceDrainTimeoutMs {
		timeoutMs = maxSliceDrainTimeoutMs
	}

	st, err := rt.residency.SetDraining(sliceID, reason)
	if err != nil {
		if errors.Is(err, ErrUnknownResidencySlice) {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice", err.Error())
			return
		}
		writeJSONError(w, http.StatusInternalServerError, "internal_error", "residency_error", err.Error())
		return
	}

	var inFlight int64
	if rt.metrics != nil {
		inFlight = rt.metrics.LocalInFlight(sliceID)
	}

	if wait && rt.metrics != nil && inFlight > 0 {
		waitCtx, cancel := context.WithTimeout(r.Context(), time.Duration(timeoutMs)*time.Millisecond)
		waitErr := rt.residency.WaitForDrain(waitCtx, sliceID, rt.metrics.LocalInFlight)
		cancel()
		inFlight = rt.metrics.LocalInFlight(sliceID)
		if waitErr != nil {
			writeJSONResponse(w, http.StatusGatewayTimeout, map[string]any{
				"error": map[string]string{
					"type":    "timeout_error",
					"code":    "drain_timeout",
					"message": fmt.Sprintf("slice %q still has local_in_flight=%d after %dms", sliceID, inFlight, timeoutMs),
				},
				"slice_id":        sliceID,
				"state":           st.State,
				"drained":         false,
				"local_in_flight": inFlight,
			})
			return
		}
	}

	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id":        sliceID,
		"action":          "drain",
		"state":           st.State,
		"drained":         inFlight == 0,
		"local_in_flight": inFlight,
		"reason":          reason,
	})
}

func (rt *meshRouter) handleAdminSliceSleep(w http.ResponseWriter, r *http.Request) {
	if rt.residency == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"residency_unavailable", "residency manager is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))

	var payload adminSliceSleepRequest
	if err := readOptionalJSONBody(w, r, &payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
		return
	}

	level := payload.Level
	if level == 0 {
		level = rt.defaultSleepLevelForSlice(sliceID)
	}
	if level != 1 && level != 2 {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_sleep_level",
			fmt.Sprintf("sleep level must be 1 or 2, got %d", level))
		return
	}

	reason := strings.TrimSpace(payload.Reason)
	if reason == "" {
		reason = fmt.Sprintf("admin slice sleep level %d", level)
	}

	var inFlightFn func(string) int64
	if rt.metrics != nil {
		inFlightFn = rt.metrics.LocalInFlight
	}

	st, err := rt.residency.MarkSleepingFromDraining(sliceID, level, reason, inFlightFn)
	if err != nil {
		switch {
		case errors.Is(err, ErrUnknownResidencySlice):
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice", err.Error())
		case errors.Is(err, ErrSliceNotDraining):
			writeJSONError(w, http.StatusConflict, "conflict_error", "slice_not_draining", err.Error())
		case errors.Is(err, ErrSliceInFlightNonZero):
			writeJSONError(w, http.StatusConflict, "conflict_error", "slice_in_flight_nonzero", err.Error())
		case errors.Is(err, ErrInvalidSleepLevel):
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_sleep_level", err.Error())
		default:
			writeJSONError(w, http.StatusInternalServerError, "internal_error", "residency_error", err.Error())
		}
		return
	}

	// Invalidate prefix affinity for this slice in O(1) and suppress breaker/scraper false trips.
	if rt.prefix != nil {
		rt.prefix.BumpSliceGeneration(sliceID)
	}
	rt.notifySliceSleep(sliceID, true)

	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id":    sliceID,
		"action":      "sleep",
		"state":       st.State,
		"sleep_level": st.SleepLevel,
		"reason":      reason,
	})
}

func (rt *meshRouter) handleAdminSliceWake(w http.ResponseWriter, r *http.Request) {
	if rt.residency == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"residency_unavailable", "residency manager is not configured")
		return
	}
	sliceID := strings.TrimSpace(r.PathValue("id"))

	var payload adminSliceWakeRequest
	if err := readOptionalJSONBody(w, r, &payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
		return
	}

	ready := true
	if payload.Ready != nil {
		ready = *payload.Ready
	}
	reason := strings.TrimSpace(payload.Reason)
	if reason == "" {
		if ready {
			reason = "admin slice wake ready"
		} else {
			reason = "admin slice waking"
		}
	}

	if !ready {
		st, err := rt.residency.MarkWaking(sliceID, reason)
		if err != nil {
			if errors.Is(err, ErrUnknownResidencySlice) {
				writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice", err.Error())
				return
			}
			writeJSONError(w, http.StatusInternalServerError, "internal_error", "residency_error", err.Error())
			return
		}
		writeJSONResponse(w, http.StatusOK, map[string]any{
			"slice_id": sliceID,
			"action":   "wake",
			"ready":    false,
			"state":    st.State,
			"reason":   reason,
		})
		return
	}

	if _, ok := rt.residency.Snapshot(sliceID); !ok {
		writeJSONError(w, http.StatusNotFound, "not_found", "unknown_slice",
			fmt.Sprintf("unknown slice %q", sliceID))
		return
	}

	// Clear sleep suppression and reset breaker cleanly before restoring ACTIVE eligibility.
	rt.notifySliceSleep(sliceID, false)
	if rt.breakers != nil {
		_ = rt.breakers.Reset(sliceID)
	}
	st, err := rt.residency.MarkActive(sliceID, reason)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "internal_error", "residency_error", err.Error())
		return
	}

	writeJSONResponse(w, http.StatusOK, map[string]any{
		"slice_id": sliceID,
		"action":   "wake",
		"ready":    true,
		"state":    st.State,
		"reason":   reason,
	})
}

func (rt *meshRouter) handleAdminRecoveryStatus(w http.ResponseWriter, _ *http.Request) {
	if rt.recovery == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"recovery_unavailable", "live recovery manager is not configured")
		return
	}
	snap := rt.snap.Load()
	meshSHA := ""
	if snap != nil {
		meshSHA = snap.meshConfigSHA256
	}
	writeJSONResponse(w, http.StatusOK, rt.recovery.StatusSnapshot(meshSHA))
}

func (rt *meshRouter) handleAdminRecoveryFailover(w http.ResponseWriter, r *http.Request) {
	if rt.recovery == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"recovery_unavailable", "live recovery manager is not configured")
		return
	}
	var payload adminRecoveryFailoverRequest
	if err := readOptionalJSONBody(w, r, &payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
		return
	}
	modelID := strings.TrimSpace(payload.ModelID)
	if modelID == "" {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "missing_model_id",
			"request JSON must specify a non-empty model_id")
		return
	}
	if !recovery.IsValidRecoveryRole(payload.TargetRole) {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_recovery_role",
			fmt.Sprintf("invalid target_role %q (expected primary, standby_dr, or edge_autonomous)", payload.TargetRole))
		return
	}

	if err := rt.recovery.ForceFailover(modelID, payload.TargetRole, payload.Reason); err != nil {
		switch {
		case errors.Is(err, recovery.ErrUnknownModel):
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_model", err.Error())
		case errors.Is(err, recovery.ErrInvalidRecoveryRole):
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_recovery_role", err.Error())
		default:
			writeJSONError(w, http.StatusInternalServerError, "internal_error", "recovery_error", err.Error())
		}
		return
	}

	st, _ := rt.recovery.ModelStatus(modelID)
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"action":   "failover",
		"model_id": modelID,
		"status":   st,
	})
}

func (rt *meshRouter) handleAdminRecoveryFailback(w http.ResponseWriter, r *http.Request) {
	if rt.recovery == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"recovery_unavailable", "live recovery manager is not configured")
		return
	}
	var payload adminRecoveryFailbackRequest
	if err := readOptionalJSONBody(w, r, &payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
		return
	}
	modelID := strings.TrimSpace(payload.ModelID)
	if modelID == "" {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "missing_model_id",
			"request JSON must specify a non-empty model_id")
		return
	}

	if err := rt.recovery.ForceFailback(modelID, payload.Reason); err != nil {
		if errors.Is(err, recovery.ErrUnknownModel) {
			writeJSONError(w, http.StatusNotFound, "not_found", "unknown_model", err.Error())
			return
		}
		writeJSONError(w, http.StatusInternalServerError, "internal_error", "recovery_error", err.Error())
		return
	}

	st, _ := rt.recovery.ModelStatus(modelID)
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"action":   "failback",
		"model_id": modelID,
		"status":   st,
	})
}

func (rt *meshRouter) handleAdminRecoveryRollback(w http.ResponseWriter, r *http.Request) {
	if rt.recovery == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable",
			"recovery_unavailable", "live recovery manager is not configured")
		return
	}
	if r.Body == nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "empty_vault_body",
			"rollback request body must contain a GoldenVault JSON payload")
		return
	}
	limited := http.MaxBytesReader(w, r.Body, recovery.MaxVaultFileBytes)
	body, readErr := io.ReadAll(limited)
	if readErr != nil {
		var maxErr *http.MaxBytesError
		if errors.As(readErr, &maxErr) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "invalid_request_error",
				"vault_too_large", "golden vault payload exceeds maximum allowed size")
			return
		}
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
			"invalid_vault_body", fmt.Sprintf("failed to read vault payload: %v", readErr))
		return
	}

	vault, parseErr := recovery.ParseGoldenVault(body)
	if parseErr != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "invalid_vault_json", parseErr.Error())
		return
	}

	goldenCfg, _, decodeErr := recovery.DecodeAndValidateMesh(vault)
	if decodeErr != nil {
		switch {
		case errors.Is(decodeErr, recovery.ErrVaultTampered):
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "vault_tampered", decodeErr.Error())
		case errors.Is(decodeErr, recovery.ErrInvalidMeshConfig):
			writeJSONError(w, http.StatusUnprocessableEntity, "invalid_request_error", "invalid_mesh_config", decodeErr.Error())
		default:
			writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "vault_verification_failed", decodeErr.Error())
		}
		return
	}

	if err := rt.Reload(goldenCfg); err != nil {
		writeJSONError(w, http.StatusUnprocessableEntity, "invalid_request_error", "rollback_reload_failed", err.Error())
		return
	}

	reason := strings.TrimSpace(r.Header.Get("X-MagicBox-Rollback-Reason"))
	if reason == "" {
		reason = "admin golden vault rollback"
	}
	curSnap := rt.snap.Load()
	rt.recovery.RecordRollback(vault.VaultSHA256, curSnap.meshConfigSHA256, reason)
	recStatus := rt.recovery.StatusSnapshot(curSnap.meshConfigSHA256)

	writeJSONResponse(w, http.StatusOK, map[string]any{
		"status":             "rolled_back",
		"mesh_name":          curSnap.cfg.Metadata.Name,
		"cluster_id":         curSnap.cfg.Metadata.ClusterID,
		"vault_sha256":       vault.VaultSHA256,
		"mesh_config_sha256": curSnap.meshConfigSHA256,
		"reload_count":       rt.reloadCount.Load(),
		"rollback_count":     recStatus.RollbackCount,
		"slices":             len(curSnap.allSliceIDs),
		"reason":             reason,
	})
}

func (rt *meshRouter) defaultSleepLevelForSlice(sliceID string) int {
	snap := rt.snap.Load()
	if snap != nil && snap.cfg != nil {
		for _, p := range snap.cfg.Pools {
			for _, sl := range p.Slices {
				if sl.SliceID == sliceID && sl.SleepMode != nil && (sl.SleepMode.DefaultLevel == 1 || sl.SleepMode.DefaultLevel == 2) {
					return sl.SleepMode.DefaultLevel
				}
			}
		}
	}
	return 1
}

func readOptionalJSONBody(w http.ResponseWriter, r *http.Request, dst any) error {
	if r.Body == nil {
		return nil
	}
	limited := http.MaxBytesReader(w, r.Body, int64(maxAdminBodyBytes))
	body, err := io.ReadAll(limited)
	if err != nil {
		return fmt.Errorf("read request body: %w", err)
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return nil
	}
	if err := json.Unmarshal(body, dst); err != nil {
		return fmt.Errorf("decode JSON body: %w", err)
	}
	return nil
}

func parseOptionalReason(w http.ResponseWriter, r *http.Request, fallback string) string {
	if r.Body == nil {
		return fallback
	}
	limited := http.MaxBytesReader(w, r.Body, int64(maxAdminBodyBytes))
	body, err := io.ReadAll(limited)
	if err != nil || len(body) == 0 {
		return fallback
	}
	var payload adminReasonRequest
	if err := json.Unmarshal(body, &payload); err == nil && strings.TrimSpace(payload.Reason) != "" {
		return strings.TrimSpace(payload.Reason)
	}
	return fallback
}

func escapePromLabel(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	return r.Replace(s)
}

func writeJSONResponse(w http.ResponseWriter, status int, payload any) {
	raw, err := json.Marshal(payload)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"type":"internal_error","code":"json_marshal_failed"}}`)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(raw)
}

func writeJSONError(w http.ResponseWriter, status int, errType, code, message string) {
	writeJSONResponse(w, status, map[string]any{
		"error": map[string]string{
			"type":    errType,
			"code":    code,
			"message": message,
		},
	})
}
