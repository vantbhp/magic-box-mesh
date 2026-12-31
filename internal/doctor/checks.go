// SPDX-License-Identifier: Apache-2.0

package doctor

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

var (
	envVarNameRE = regexp.MustCompile(`^[A-Z_][A-Z0-9_]{1,63}$`)

	// Split token markers prevent static secret scanners from flagging detector rules.
	secretMarkers = []string{
		"sk" + "-",
		"ts" + "key-",
		"gh" + "p_",
		"gh" + "o_",
		"github_" + "pat_",
		"AK" + "IA",
		"nv" + "api-",
		"BEGIN " + "PRIVATE KEY",
		"Bearer ",
	}
)

type orderedSlice struct {
	PoolID string
	Pool   planner.PoolConfig
	Slice  planner.SliceConfig
}

// Run executes all 8 deterministic doctor checks (MESH-DOC-01..08) in live or mock mode
// and aggregates the overall status (any FAIL -> FAIL; else any WARN -> WARN; else PASS).
func Run(ctx context.Context, cfg *planner.MeshConfig, opts Options) (*DoctorReport, error) {
	if ctx == nil {
		return nil, errors.New("doctor: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	mockProfile, err := NormalizeMockProfile(string(opts.MockEnv))
	if err != nil {
		return nil, err
	}

	mode := "live"
	if mockProfile != MockNone {
		mode = "mock"
	}

	envLookup := opts.EnvLookup
	if envLookup == nil {
		envLookup = os.LookupEnv
	}

	var probeClient *http.Client
	closeClient := func() {}
	if mockProfile == MockNone && cfg != nil && countSlices(cfg) > 0 {
		probeClient, closeClient = newSafeProbeClient(opts)
	}
	defer closeClient()

	checks := []DoctorCheck{
		check01ConfigGuards(cfg, mockProfile),
		check02BindSecurity(cfg, mockProfile, opts.AllowPublicFlag),
		check03NetworkPosture(cfg, mockProfile),
		check04AuthSecretHygiene(cfg, mockProfile, envLookup),
		check05FileDescriptorLimit(mockProfile),
		check06UpstreamHealth(ctx, cfg, mockProfile, probeClient, envLookup),
		check07UpstreamMetrics(ctx, cfg, mockProfile, probeClient, envLookup),
		check08CanaryPatchReadiness(cfg, mockProfile),
	}

	overall := aggregateStatus(checks)
	meshName := ""
	if cfg != nil {
		meshName = cfg.Metadata.Name
	}

	return &DoctorReport{
		Mode:          mode,
		MockProfile:   mockProfile,
		MeshName:      meshName,
		OverallStatus: overall,
		GeneratedAt:   time.Now().UTC(),
		Checks:        checks,
	}, nil
}

func aggregateStatus(checks []DoctorCheck) CheckStatus {
	hasWarn := false
	for _, c := range checks {
		switch c.Status {
		case StatusFail:
			return StatusFail
		case StatusWarn:
			hasWarn = true
		}
	}
	if hasWarn {
		return StatusWarn
	}
	return StatusPass
}

func countSlices(cfg *planner.MeshConfig) int {
	if cfg == nil {
		return 0
	}
	total := 0
	for _, p := range cfg.Pools {
		total += len(p.Slices)
	}
	return total
}

func sortedSlices(cfg *planner.MeshConfig) []orderedSlice {
	if cfg == nil {
		return nil
	}
	out := make([]orderedSlice, 0, countSlices(cfg))
	for _, p := range cfg.Pools {
		for _, sl := range p.Slices {
			out = append(out, orderedSlice{PoolID: p.PoolID, Pool: p, Slice: sl})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].PoolID != out[j].PoolID {
			return out[i].PoolID < out[j].PoolID
		}
		return out[i].Slice.SliceID < out[j].Slice.SliceID
	})
	return out
}

func check01ConfigGuards(cfg *planner.MeshConfig, mockProfile MockProfile) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDConfigGuards,
		Name:    "Config & Physical Mesh Guards",
	}

	if cfg == nil {
		if mockProfile != MockNone {
			check.Status = StatusPass
			check.Detail = fmt.Sprintf("no mesh.yaml supplied; static MESH-GUARD-01..10 checks skipped under mock profile %s", mockProfile)
			return check
		}
		check.Status = StatusWarn
		check.Detail = "no mesh.yaml supplied; MESH-GUARD-01..10 physical topology guards were not evaluated"
		check.Remediation = "Pass --mesh <mesh.yaml> to validate physical silicon, quantization, and security invariants"
		return check
	}

	violations := planner.Validate(cfg)
	errCount := 0
	warnCount := 0
	infoCount := 0
	var firstErr *planner.GuardViolation
	var firstWarn *planner.GuardViolation

	for i := range violations {
		v := &violations[i]
		switch v.Severity {
		case planner.SeverityError:
			errCount++
			if firstErr == nil {
				firstErr = v
			}
		case planner.SeverityWarn:
			warnCount++
			if firstWarn == nil {
				firstWarn = v
			}
		case planner.SeverityInfo:
			infoCount++
		}
	}

	if errCount > 0 {
		check.Status = StatusFail
		check.Detail = fmt.Sprintf(
			"planner.Validate reported %d error(s), %d warning(s); first error [%s %s]: %s",
			errCount, warnCount, firstErr.Code, firstErr.Scope, firstErr.Message,
		)
		check.Remediation = firstErr.Remediation
		return check
	}

	if warnCount > 0 {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf(
			"planner.Validate passed with %d warning(s) and %d info(s); first warning [%s %s]: %s",
			warnCount, infoCount, firstWarn.Code, firstWarn.Scope, firstWarn.Message,
		)
		check.Remediation = firstWarn.Remediation
		return check
	}

	check.Status = StatusPass
	check.Detail = fmt.Sprintf(
		"all MESH-GUARD-01..10 physical and schema guards passed (%d node(s), %d pool(s), %d slice(s), %d info)",
		len(cfg.Nodes), len(cfg.Pools), countSlices(cfg), infoCount,
	)
	return check
}

func check04AuthSecretHygiene(
	cfg *planner.MeshConfig,
	mockProfile MockProfile,
	envLookup func(string) (string, bool),
) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDAuthSecrets,
		Name:    "Auth & Secret Hygiene",
	}

	if cfg == nil {
		check.Status = StatusPass
		check.Detail = "no mesh.yaml supplied; zero inline credentials detected"
		return check
	}

	var inlineFailures []string
	runtimeEnvSet := make(map[string]struct{})

	validateEnvField := func(scope, name string, trackRuntime bool) {
		if strings.TrimSpace(name) == "" {
			return
		}
		if hasSecretMarker(name) || !envVarNameRE.MatchString(name) {
			inlineFailures = append(inlineFailures, fmt.Sprintf(
				"%s must be an uppercase env var name, never an inline secret",
				scope,
			))
			return
		}
		if trackRuntime {
			runtimeEnvSet[name] = struct{}{}
		}
	}

	if cfg.Network.Auth != nil {
		validateEnvField("network.auth.data_plane_bearer_env", cfg.Network.Auth.DataPlaneBearerEnv, true)
		validateEnvField("network.auth.admin_bearer_env", cfg.Network.Auth.AdminBearerEnv, true)
		validateEnvField("network.auth.admin_api_key_env", cfg.Network.Auth.AdminAPIKeyEnv, true)
	}
	if cfg.Network.SSH != nil {
		validateEnvField("network.ssh.identity_file_env", cfg.Network.SSH.IdentityFileEnv, false)
	}

	for _, pool := range cfg.Pools {
		validateEnvField("pool:"+pool.PoolID+".patch_env_var", pool.PatchEnvVar, false)
		for _, sl := range pool.Slices {
			validateEnvField("slice:"+sl.SliceID+".api_key_env", sl.APIKeyEnv, true)
			if hasSecretMarker(sl.Endpoint) {
				inlineFailures = append(inlineFailures, fmt.Sprintf(
					"slice %q endpoint contains a secret-like token marker",
					sl.SliceID,
				))
				continue
			}
			parsed, parseErr := url.Parse(strings.TrimSpace(sl.Endpoint))
			if parseErr == nil && parsed.User != nil {
				inlineFailures = append(inlineFailures, fmt.Sprintf(
					"slice %q endpoint embeds userinfo credentials in URL",
					sl.SliceID,
				))
			}
		}
	}

	if len(inlineFailures) > 0 {
		sort.Strings(inlineFailures)
		check.Status = StatusFail
		check.Detail = strings.Join(inlineFailures, "; ")
		check.Remediation = "Remove all inline tokens/credentials from mesh.yaml and reference environment variable names matching ^[A-Z_][A-Z0-9_]{1,63}$"
		return check
	}

	runtimeVars := sortedMapKeys(runtimeEnvSet)
	if mockProfile != MockNone {
		check.Status = StatusPass
		check.Detail = fmt.Sprintf(
			"zero inline credentials detected; mock profile %s assumes %d configured auth env var(s) are populated at runtime",
			mockProfile, len(runtimeVars),
		)
		return check
	}

	if len(runtimeVars) == 0 {
		check.Status = StatusPass
		check.Detail = "zero inline credentials detected; no runtime auth environment variables configured"
		return check
	}

	var missingVars []string
	for _, varName := range runtimeVars {
		val, ok := envLookup(varName)
		if !ok || strings.TrimSpace(val) == "" {
			missingVars = append(missingVars, varName)
		}
	}

	if len(missingVars) > 0 {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf(
			"zero inline credentials detected, but %d configured auth env var(s) are unset: %s",
			len(missingVars), strings.Join(missingVars, ", "),
		)
		check.Remediation = "Export all configured auth environment variables in the runtime shell or secret manager before starting serve"
		return check
	}

	check.Status = StatusPass
	check.Detail = fmt.Sprintf(
		"zero inline credentials detected; all %d configured auth env var(s) are set in runtime environment",
		len(runtimeVars),
	)
	return check
}

func check05FileDescriptorLimit(mockProfile MockProfile) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDFileDescr,
		Name:    "File Descriptor Limit (RLIMIT_NOFILE)",
	}

	if mockProfile != MockNone {
		check.Status = StatusPass
		check.Detail = fmt.Sprintf(
			"mock profile %s: simulated soft RLIMIT_NOFILE is 65536 (hard 65536), meets recommended >= %d",
			mockProfile, minRecommendedNoFile,
		)
		return check
	}

	lim, err := getNoFileLimit()
	if err != nil {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf("unable to query process RLIMIT_NOFILE: %v", err)
		check.Remediation = "Verify process open-file limit is >= 4096 (e.g. 'ulimit -n 65536')"
		return check
	}
	if !lim.Supported {
		check.Status = StatusPass
		check.Detail = "RLIMIT_NOFILE check is not applicable on this operating system"
		return check
	}
	if lim.Soft < minRecommendedNoFile {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf(
			"soft RLIMIT_NOFILE is %d (hard %d), below recommended minimum %d for concurrent SSE streaming",
			lim.Soft, lim.Hard, minRecommendedNoFile,
		)
		check.Remediation = "Raise the open-file soft limit to >= 4096 (e.g. 'ulimit -n 65536' or systemd LimitNOFILE=65536)"
		return check
	}

	check.Status = StatusPass
	check.Detail = fmt.Sprintf(
		"soft RLIMIT_NOFILE is %d (hard %d), meets recommended >= %d",
		lim.Soft, lim.Hard, minRecommendedNoFile,
	)
	return check
}

func check06UpstreamHealth(
	ctx context.Context,
	cfg *planner.MeshConfig,
	mockProfile MockProfile,
	client *http.Client,
	envLookup func(string) (string, bool),
) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDSliceHealth,
		Name:    "Upstream Slice Health Probes",
	}

	if mockProfile != MockNone {
		sliceCount := countSlices(cfg)
		switch mockProfile {
		case MockTailscaleDown:
			check.Status = StatusFail
			check.Detail = "mock profile tailscale_down: upstream slice /health probes failed because Tailnet overlay is offline"
			check.Remediation = "Restore Tailscale connectivity and verify upstream slice /health endpoints return HTTP 200"
		case MockZombieSliceDegraded:
			check.Status = StatusWarn
			check.Detail = "mock profile zombie_slice_degraded: 1 slice returns HTTP 200 on /health while decode TBT watchdog flags a zombie stall (degraded pool capacity)"
			check.Remediation = "Inspect breaker state via /admin/v1/state and drain/restart the stalled accelerator slice"
		case MockMixed3VendorHealthy:
			check.Status = StatusPass
			check.Detail = fmt.Sprintf(
				"mock profile %s: simulated /health probes returned HTTP 200 across multi-vendor slices (%d configured slice(s), zero redirects)",
				mockProfile, sliceCount,
			)
		default:
			check.Status = StatusPass
			check.Detail = fmt.Sprintf(
				"mock profile %s: simulated /health probes returned HTTP 200 across all slices (%d configured slice(s), zero redirects)",
				mockProfile, sliceCount,
			)
		}
		return check
	}

	slices := sortedSlices(cfg)
	if len(slices) == 0 {
		check.Status = StatusWarn
		check.Detail = "no upstream slices configured to probe for /health"
		check.Remediation = "Pass --mesh <mesh.yaml> containing serving pools and slices"
		return check
	}

	healthyCount := 0
	var redirectFailures []string
	var probeFailures []string

	for _, entry := range slices {
		if ctxErr := ctx.Err(); ctxErr != nil {
			probeFailures = append(probeFailures, fmt.Sprintf("%s: %v", entry.Slice.SliceID, ctxErr))
			continue
		}
		healthPath := entry.Slice.HealthPath
		if strings.TrimSpace(healthPath) == "" {
			healthPath = "/health"
		}
		targetURL, urlErr := joinEndpointPath(entry.Slice.Endpoint, healthPath)
		if urlErr != nil {
			probeFailures = append(probeFailures, fmt.Sprintf("%s: %v", entry.Slice.SliceID, urlErr))
			continue
		}

		bearer := lookupOptionalToken(entry.Slice.APIKeyEnv, envLookup)
		res := probeEndpoint(ctx, client, targetURL, bearer, maxHealthProbeBytes)
		switch {
		case res.RedirectBlocked:
			redirectFailures = append(redirectFailures, fmt.Sprintf(
				"%s: blocked HTTP %d redirect (zero-redirect SSRF guard)",
				entry.Slice.SliceID, res.StatusCode,
			))
		case res.Err != nil:
			probeFailures = append(probeFailures, fmt.Sprintf("%s: %v", entry.Slice.SliceID, res.Err))
		case res.StatusCode >= 200 && res.StatusCode <= 299:
			healthyCount++
		default:
			probeFailures = append(probeFailures, fmt.Sprintf(
				"%s: unexpected HTTP %d on %s",
				entry.Slice.SliceID, res.StatusCode, healthPath,
			))
		}
	}

	if len(redirectFailures) > 0 {
		check.Status = StatusFail
		check.Detail = fmt.Sprintf(
			"redirect trap detected on %d slice(s): %s",
			len(redirectFailures), strings.Join(redirectFailures, "; "),
		)
		check.Remediation = "Point slice endpoints directly to backend inference sockets without HTTP 3xx redirects"
		return check
	}

	if len(probeFailures) > 0 {
		if healthyCount == 0 {
			check.Status = StatusFail
		} else {
			check.Status = StatusWarn
		}
		check.Detail = fmt.Sprintf(
			"%d/%d slice health probes succeeded; failures: %s",
			healthyCount, len(slices), strings.Join(probeFailures, "; "),
		)
		check.Remediation = "Ensure backend inference engines are running and reachable at each slice's health_path"
		return check
	}

	check.Status = StatusPass
	check.Detail = fmt.Sprintf(
		"all %d/%d upstream slice health probes returned HTTP 2xx with zero redirects",
		healthyCount, len(slices),
	)
	return check
}

func check07UpstreamMetrics(
	ctx context.Context,
	cfg *planner.MeshConfig,
	mockProfile MockProfile,
	client *http.Client,
	envLookup func(string) (string, bool),
) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDSliceMetrics,
		Name:    "Upstream Prometheus /metrics Scrapeability",
	}

	slices := sortedSlices(cfg)
	passiveCount := 0
	for _, entry := range slices {
		if entry.Slice.TelemetryAdapter == planner.AdapterPassiveOnly {
			passiveCount++
		}
	}

	if mockProfile != MockNone {
		switch mockProfile {
		case MockTailscaleDown:
			check.Status = StatusFail
			check.Detail = "mock profile tailscale_down: upstream Prometheus /metrics endpoints unreachable over offline Tailnet"
			check.Remediation = "Restore Tailscale connectivity and verify /metrics exposition on every worker slice"
		case MockZombieSliceDegraded:
			check.Status = StatusWarn
			check.Detail = "mock profile zombie_slice_degraded: 1 slice /metrics scrape is stale or reporting saturated KV usage while remaining slices are scrapeable"
			check.Remediation = "Inspect slice telemetry exporter health and confirm Prometheus metrics update within stale_after_ms"
		default:
			if passiveCount > 0 {
				check.Status = StatusWarn
				check.Detail = fmt.Sprintf(
					"mock profile %s: %d/%d slice(s) use passive_only telemetry; active Prometheus queue/KV scoring is disabled for those slices",
					mockProfile, passiveCount, len(slices),
				)
				check.Remediation = "Configure an active Prometheus telemetry_adapter where supported for queue and KV-cache visibility"
				return check
			}
			check.Status = StatusPass
			check.Detail = fmt.Sprintf(
				"mock profile %s: simulated Prometheus /metrics scrapes returned HTTP 200 across all active slices (%d configured slice(s), zero redirects)",
				mockProfile, len(slices),
			)
		}
		return check
	}

	if len(slices) == 0 {
		check.Status = StatusWarn
		check.Detail = "no upstream slices configured to verify Prometheus /metrics scrapeability"
		check.Remediation = "Pass --mesh <mesh.yaml> containing serving pools and slices"
		return check
	}

	if cfg.Telemetry.Enabled != nil && !*cfg.Telemetry.Enabled {
		check.Status = StatusWarn
		check.Detail = "telemetry scraping is disabled in mesh.yaml; router will fall back to local in-flight tracking only"
		check.Remediation = "Enable telemetry.enabled: true to unlock Prometheus queue and KV-cache admission scoring"
		return check
	}

	maxScrapeBytes := cfg.Telemetry.MaxScrapeBodyBytes
	if maxScrapeBytes <= 0 {
		maxScrapeBytes = planner.DefaultMaxScrapeBody
	}

	attempted := 0
	scrapeable := 0
	var redirectFailures []string
	var scrapeFailures []string

	for _, entry := range slices {
		if entry.Slice.TelemetryAdapter == planner.AdapterPassiveOnly {
			continue
		}
		attempted++
		if ctxErr := ctx.Err(); ctxErr != nil {
			scrapeFailures = append(scrapeFailures, fmt.Sprintf("%s: %v", entry.Slice.SliceID, ctxErr))
			continue
		}
		metricsPath := entry.Slice.MetricsPath
		if strings.TrimSpace(metricsPath) == "" {
			metricsPath = "/metrics"
		}
		targetURL, urlErr := joinEndpointPath(entry.Slice.Endpoint, metricsPath)
		if urlErr != nil {
			scrapeFailures = append(scrapeFailures, fmt.Sprintf("%s: %v", entry.Slice.SliceID, urlErr))
			continue
		}

		bearer := lookupOptionalToken(entry.Slice.APIKeyEnv, envLookup)
		res := probeEndpoint(ctx, client, targetURL, bearer, maxScrapeBytes)
		switch {
		case res.RedirectBlocked:
			redirectFailures = append(redirectFailures, fmt.Sprintf(
				"%s: blocked HTTP %d redirect on %s (zero-redirect SSRF guard)",
				entry.Slice.SliceID, res.StatusCode, metricsPath,
			))
		case res.Err != nil:
			scrapeFailures = append(scrapeFailures, fmt.Sprintf("%s: %v", entry.Slice.SliceID, res.Err))
		case res.BodyExceeded:
			scrapeFailures = append(scrapeFailures, fmt.Sprintf(
				"%s: /metrics body exceeded cap of %d bytes",
				entry.Slice.SliceID, maxScrapeBytes,
			))
		case res.StatusCode >= 200 && res.StatusCode <= 299:
			modelFilter := entry.Pool.UpstreamModelID
			if modelFilter == "" {
				modelFilter = entry.Pool.ModelID
			}
			override := resolveDoctorMetricOverride(cfg.Telemetry.Adapters, entry.Slice.SliceID, entry.PoolID, entry.Slice.TelemetryAdapter)
			snap, parseErr := telemetry.ParsePrometheusStream(
				bytes.NewReader(res.Body),
				entry.Slice.TelemetryAdapter,
				modelFilter,
				override,
				maxScrapeBytes,
			)
			if parseErr != nil {
				scrapeFailures = append(scrapeFailures, fmt.Sprintf(
					"%s: failed to parse Prometheus /metrics (%s): %v",
					entry.Slice.SliceID, entry.Slice.TelemetryAdapter, parseErr,
				))
			} else if snap.MatchedSeries == 0 {
				scrapeFailures = append(scrapeFailures, fmt.Sprintf(
					"%s: /metrics returned HTTP %d but matched 0 required %s queue/KV series (verify --enable-metrics and --served-model-name)",
					entry.Slice.SliceID, res.StatusCode, entry.Slice.TelemetryAdapter,
				))
			} else {
				scrapeable++
			}
		default:
			scrapeFailures = append(scrapeFailures, fmt.Sprintf(
				"%s: unexpected HTTP %d on %s",
				entry.Slice.SliceID, res.StatusCode, metricsPath,
			))
		}
	}

	if len(redirectFailures) > 0 {
		check.Status = StatusFail
		check.Detail = fmt.Sprintf(
			"redirect trap detected on %d /metrics probe(s): %s",
			len(redirectFailures), strings.Join(redirectFailures, "; "),
		)
		check.Remediation = "Serve Prometheus /metrics directly from backend inference sockets without HTTP 3xx redirects"
		return check
	}

	if len(scrapeFailures) > 0 {
		if scrapeable == 0 && passiveCount == 0 {
			check.Status = StatusFail
		} else {
			check.Status = StatusWarn
		}
		check.Detail = fmt.Sprintf(
			"%d/%d active /metrics scrapes succeeded (%d passive_only); failures: %s",
			scrapeable, attempted, passiveCount, strings.Join(scrapeFailures, "; "),
		)
		check.Remediation = "Verify Prometheus exposition on each slice's metrics_path or switch unsupported slices to passive_only"
		return check
	}

	if passiveCount > 0 {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf(
			"%d/%d active /metrics scrapes succeeded, but %d slice(s) use passive_only telemetry (local in-flight fallback only)",
			scrapeable, attempted, passiveCount,
		)
		check.Remediation = "Enable a Prometheus telemetry_adapter where supported to obtain live KV-cache and queue depth metrics"
		return check
	}

	check.Status = StatusPass
	check.Detail = fmt.Sprintf(
		"all %d/%d upstream Prometheus /metrics endpoints are scrapeable with matched queue/KV series and zero redirects",
		scrapeable, attempted,
	)
	return check
}

func resolveDoctorMetricOverride(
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

func check08CanaryPatchReadiness(cfg *planner.MeshConfig, mockProfile MockProfile) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDCanaryPatch,
		Name:    "Canary & Surgical Patch Readiness",
	}

	if cfg == nil {
		if mockProfile == MockZombieSliceDegraded {
			check.Status = StatusWarn
			check.Detail = "mock profile zombie_slice_degraded: simulated surgical canary slice degradation detected; verify USE_PATCH=0 vanilla fallback before resuming traffic"
			check.Remediation = "Inspect canary rollback status via /admin/v1/state and keep traffic pinned to USE_PATCH=0 baseline until recovery"
			return check
		}
		check.Status = StatusPass
		check.Detail = "no mesh.yaml supplied; canary and USE_PATCH provenance checks skipped"
		return check
	}

	poolByID := make(map[string]planner.PoolConfig, len(cfg.Pools))
	vanillaModels := make(map[string]bool)
	surgicalPools := 0
	vanillaPools := 0
	var failReasons []string
	var warnReasons []string

	for _, pool := range cfg.Pools {
		poolByID[pool.PoolID] = pool
		switch pool.PatchMode {
		case planner.PatchVanilla:
			vanillaPools++
			vanillaModels[pool.ModelID] = true
		case planner.PatchSurgical:
			surgicalPools++
		default:
			failReasons = append(failReasons, fmt.Sprintf(
				"pool %q has invalid patch_mode %q (expected vanilla or surgical)",
				pool.PoolID, pool.PatchMode,
			))
		}

		wantPatch := pool.PatchMode == planner.PatchSurgical
		for _, sl := range pool.Slices {
			if sl.UsePatch != wantPatch {
				failReasons = append(failReasons, fmt.Sprintf(
					"slice %q use_patch=%t contradicts pool %q patch_mode=%q",
					sl.SliceID, sl.UsePatch, pool.PoolID, pool.PatchMode,
				))
			}
		}
	}

	for _, pool := range cfg.Pools {
		if pool.Role == "canary_surgical" {
			if pool.PatchMode != planner.PatchSurgical {
				failReasons = append(failReasons, fmt.Sprintf(
					"pool %q has role=canary_surgical but patch_mode=%q",
					pool.PoolID, pool.PatchMode,
				))
			}
			if !vanillaModels[pool.ModelID] {
				failReasons = append(failReasons, fmt.Sprintf(
					"canary_surgical pool %q for model %q lacks a paired vanilla (USE_PATCH=0) fallback pool",
					pool.PoolID, pool.ModelID,
				))
			}
		}
	}

	enabledExperiments := 0
	if cfg.Canary.Enabled {
		for _, exp := range cfg.Canary.Experiments {
			if exp.Enabled != nil && !*exp.Enabled {
				continue
			}
			enabledExperiments++
			basePool, baseOK := poolByID[exp.BaselinePoolID]
			canaryPool, canaryOK := poolByID[exp.CanaryPoolID]
			if !baseOK || !canaryOK {
				failReasons = append(failReasons, fmt.Sprintf(
					"canary experiment %q references missing baseline (%q) or canary (%q) pool",
					exp.ExperimentID, exp.BaselinePoolID, exp.CanaryPoolID,
				))
				continue
			}
			if basePool.PatchMode != planner.PatchVanilla {
				failReasons = append(failReasons, fmt.Sprintf(
					"canary experiment %q baseline pool %q must use patch_mode=vanilla (USE_PATCH=0)",
					exp.ExperimentID, basePool.PoolID,
				))
			}
			if canaryPool.PatchMode != planner.PatchSurgical {
				failReasons = append(failReasons, fmt.Sprintf(
					"canary experiment %q canary pool %q must use patch_mode=surgical (USE_PATCH=1)",
					exp.ExperimentID, canaryPool.PoolID,
				))
			}
			if basePool.ModelID != exp.ModelID || canaryPool.ModelID != exp.ModelID {
				failReasons = append(failReasons, fmt.Sprintf(
					"canary experiment %q pools do not both serve model %q",
					exp.ExperimentID, exp.ModelID,
				))
			}
			if basePool.WeightDType != canaryPool.WeightDType {
				failReasons = append(failReasons, fmt.Sprintf(
					"canary experiment %q baseline dtype (%q) and canary dtype (%q) differ",
					exp.ExperimentID, basePool.WeightDType, canaryPool.WeightDType,
				))
			}
			if exp.AutoRollback.Enabled != nil && !*exp.AutoRollback.Enabled {
				warnReasons = append(warnReasons, fmt.Sprintf(
					"canary experiment %q has auto_rollback disabled",
					exp.ExperimentID,
				))
			} else if exp.AutoRollback.StickyRollback != nil && !*exp.AutoRollback.StickyRollback {
				warnReasons = append(warnReasons, fmt.Sprintf(
					"canary experiment %q has sticky_rollback disabled (risk of rollback oscillation)",
					exp.ExperimentID,
				))
			}
		}
	}

	if len(failReasons) > 0 {
		sort.Strings(failReasons)
		check.Status = StatusFail
		check.Detail = strings.Join(failReasons, "; ")
		check.Remediation = "Align slice use_patch with pool patch_mode and pair every surgical canary pool with a vanilla (USE_PATCH=0) baseline pool"
		return check
	}

	if mockProfile == MockZombieSliceDegraded {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf(
			"mock profile zombie_slice_degraded: surgical slice health degraded (%d surgical, %d vanilla pool(s)); verify USE_PATCH=0 rollback headroom before expanding rollout",
			surgicalPools, vanillaPools,
		)
		check.Remediation = "Keep sticky auto-rollback enabled and drain the degraded slice before resuming canary traffic"
		return check
	}

	if len(warnReasons) > 0 {
		sort.Strings(warnReasons)
		check.Status = StatusWarn
		check.Detail = strings.Join(warnReasons, "; ")
		check.Remediation = "Enable auto_rollback and sticky_rollback on all active surgical canary experiments"
		return check
	}

	check.Status = StatusPass
	if enabledExperiments > 0 {
		check.Detail = fmt.Sprintf(
			"canary readiness verified: %d active experiment(s) pair vanilla (USE_PATCH=0) baseline and surgical (USE_PATCH=1) pools with sticky auto-rollback",
			enabledExperiments,
		)
	} else {
		check.Detail = fmt.Sprintf(
			"USE_PATCH provenance consistent across %d pool(s) (%d surgical, %d vanilla); no active canary experiments",
			len(cfg.Pools), surgicalPools, vanillaPools,
		)
	}
	return check
}

func hasSecretMarker(s string) bool {
	for _, marker := range secretMarkers {
		if strings.Contains(s, marker) {
			return true
		}
	}
	return false
}

func lookupOptionalToken(envVar string, envLookup func(string) (string, bool)) string {
	name := strings.TrimSpace(envVar)
	if name == "" || !envVarNameRE.MatchString(name) {
		return ""
	}
	val, ok := envLookup(name)
	if !ok {
		return ""
	}
	return strings.TrimSpace(val)
}
