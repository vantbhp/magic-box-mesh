// SPDX-License-Identifier: Apache-2.0

package router

import (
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
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

type adminReasonRequest struct {
	Reason string `json:"reason"`
}

type adminStateResponse struct {
	MeshName          string                                    `json:"mesh_name"`
	ClusterID         string                                    `json:"cluster_id"`
	OperationalState  OperationalState                          `json:"operational_state"`
	Draining          bool                                      `json:"draining"`
	Stats             ProxyStats                                `json:"stats"`
	PrefixCacheBlocks int                                       `json:"prefix_cache_blocks"`
	Slices            map[string]telemetry.SliceMetricsSnapshot `json:"slices"`
	Breakers          map[string]breaker.SliceBreakerStatus     `json:"breakers"`
	Canaries          map[string]canary.ExperimentStatus        `json:"canaries"`
	TimestampUTC      string                                    `json:"timestamp_utc"`
}

func (rt *meshRouter) buildAdminMux() *http.ServeMux {
	mux := http.NewServeMux()

	// Read-only health, readiness, Prometheus metrics, and state endpoints.
	mux.HandleFunc("GET /healthz", rt.handleHealthz)
	mux.HandleFunc("GET /readyz", rt.handleReadyz)
	mux.HandleFunc("GET /metrics", rt.handleAdminMetrics)
	mux.HandleFunc("GET /admin/v1/state", rt.handleAdminState)

	// Mutating admin endpoints: strictly guarded by constant-time AdminAPIKeyEnv auth (FOUNDER LOCK #2b).
	mux.HandleFunc("POST /admin/v1/drain", rt.requireAdminAuth(rt.handleAdminDrain))
	mux.HandleFunc("POST /admin/v1/breaker/{id}/open", rt.requireAdminAuth(rt.handleAdminBreakerOpen))
	mux.HandleFunc("POST /admin/v1/breaker/{id}/drain", rt.requireAdminAuth(rt.handleAdminBreakerDrain))
	mux.HandleFunc("POST /admin/v1/breaker/{id}/reset", rt.requireAdminAuth(rt.handleAdminBreakerReset))
	mux.HandleFunc("POST /admin/v1/canary/{id}/rollback", rt.requireAdminAuth(rt.handleAdminCanaryRollback))
	mux.HandleFunc("POST /admin/v1/canary/{id}/resume", rt.requireAdminAuth(rt.handleAdminCanaryResume))

	return mux
}

func (rt *meshRouter) adminAuthEnvName() string {
	if rt.cfg == nil || rt.cfg.Network.Auth == nil {
		return ""
	}
	if rt.cfg.Network.Auth.AdminAPIKeyEnv != "" {
		return rt.cfg.Network.Auth.AdminAPIKeyEnv
	}
	return rt.cfg.Network.Auth.AdminBearerEnv
}

// requireAdminAuth enforces constant-time SHA-256 + crypto/subtle token verification
// on all mutating POST /admin/v1/* endpoints whenever AdminAPIKeyEnv/AdminBearerEnv is set.
func (rt *meshRouter) requireAdminAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		envName := rt.adminAuthEnvName()
		if envName == "" {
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

func (rt *meshRouter) authorizeDataPlane(w http.ResponseWriter, r *http.Request) bool {
	if rt.cfg == nil || rt.cfg.Network.Auth == nil || rt.cfg.Network.Auth.DataPlaneBearerEnv == "" {
		return true
	}

	expected, ok := rt.envLookup(rt.cfg.Network.Auth.DataPlaneBearerEnv)
	if !ok || len(expected) == 0 {
		writeJSONError(w, http.StatusUnauthorized, "authentication_error",
			"data_plane_auth_unconfigured", "configured data-plane bearer token is unset or empty")
		return false
	}

	provided := extractBearerToken(r.Header.Get("Authorization"))
	if !constantTimeTokenEqual(provided, expected) {
		writeJSONError(w, http.StatusUnauthorized, "authentication_error",
			"invalid_bearer_token", "missing or invalid bearer token")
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
	state := rt.OperationalState()
	w.Header().Set(HeaderMeshState, strings.ToLower(string(state)))
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"status":            "ok",
		"mesh_name":         rt.cfg.Metadata.Name,
		"operational_state": state,
	})
}

func (rt *meshRouter) handleReadyz(w http.ResponseWriter, _ *http.Request) {
	state := rt.OperationalState()
	w.Header().Set(HeaderMeshState, strings.ToLower(string(state)))
	if state == OpStateSteady || state == OpStateDegraded {
		writeJSONResponse(w, http.StatusOK, map[string]any{
			"ready":             true,
			"mesh_name":         rt.cfg.Metadata.Name,
			"operational_state": state,
		})
		return
	}

	w.Header().Set("Retry-After", "2")
	writeJSONResponse(w, http.StatusServiceUnavailable, map[string]any{
		"ready":             false,
		"mesh_name":         rt.cfg.Metadata.Name,
		"operational_state": state,
	})
}

func (rt *meshRouter) handleAdminState(w http.ResponseWriter, _ *http.Request) {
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
	prefixBlocks := 0
	if rt.prefix != nil {
		prefixBlocks = rt.prefix.Size()
	}

	resp := adminStateResponse{
		MeshName:          rt.cfg.Metadata.Name,
		ClusterID:         rt.cfg.Metadata.ClusterID,
		OperationalState:  rt.OperationalState(),
		Draining:          rt.IsDraining(),
		Stats:             rt.Stats(),
		PrefixCacheBlocks: prefixBlocks,
		Slices:            slicesSnap,
		Breakers:          breakersSnap,
		Canaries:          canariesSnap,
		TimestampUTC:      rt.clock().UTC().Format(time.RFC3339),
	}
	writeJSONResponse(w, http.StatusOK, resp)
}

func (rt *meshRouter) handleAdminMetrics(w http.ResponseWriter, _ *http.Request) {
	stats := rt.Stats()
	opState := rt.OperationalState()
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

	b.WriteString("# HELP magic_box_mesh_rejected_413_total Requests rejected with HTTP 413.\n")
	b.WriteString("# TYPE magic_box_mesh_rejected_413_total counter\n")
	fmt.Fprintf(&b, "magic_box_mesh_rejected_413_total %d\n", stats.Rejected413)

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

			b.WriteString("# HELP magic_box_mesh_slice_kv_usage Observed KV cache utilization ratio per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_kv_usage gauge\n")
			for _, id := range ids {
				snap := snaps[id]
				if snap.HasKVUsage && isFinite(snap.KVUsage) {
					esc := escapePromLabel(id)
					fmt.Fprintf(&b, "magic_box_mesh_slice_kv_usage{slice_id=\"%s\"} %s\n",
						esc, strconv.FormatFloat(snap.KVUsage, 'f', 6, 64))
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
			b.WriteString("# HELP magic_box_mesh_slice_breaker_trips_total Total circuit breaker trips per slice.\n")
			b.WriteString("# TYPE magic_box_mesh_slice_breaker_trips_total counter\n")
			for _, id := range ids {
				st := bSnaps[id]
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_slice_breaker_trips_total{slice_id=\"%s\",state=\"%s\"} %d\n",
					esc, escapePromLabel(string(st.State)), st.TripCount)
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
				fmt.Fprintf(&b, "magic_box_mesh_canary_shadow_dispatched_total{experiment_id=\"%s\",state=\"%s\"} %d\n",
					esc, escapePromLabel(string(st.State)), st.ShadowDispatched)
			}

			b.WriteString("# HELP magic_box_mesh_canary_shadow_dropped_total Shadow requests dropped.\n")
			b.WriteString("# TYPE magic_box_mesh_canary_shadow_dropped_total counter\n")
			for _, id := range ids {
				st := cSnaps[id]
				esc := escapePromLabel(id)
				fmt.Fprintf(&b, "magic_box_mesh_canary_shadow_dropped_total{experiment_id=\"%s\",state=\"%s\"} %d\n",
					esc, escapePromLabel(string(st.State)), st.ShadowDropped)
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
