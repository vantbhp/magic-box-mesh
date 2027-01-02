// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/canary"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/router"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
	"github.com/vantbhp/magic-box-mesh/internal/version"
)

const (
	serveReadHeaderTimeout    = 10 * time.Second
	serveAdminReadTimeout     = 10 * time.Second
	serveAdminWriteTimeout    = 60 * time.Second
	serveAdminMaxHeaderBytes  = 1 << 20
	serveDataIdleTimeout      = 120 * time.Second
	serveAdminIdleTimeout     = 60 * time.Second
	serveAdminShutdownTimeout = 5 * time.Second
	serveDefaultDrainTimeout  = 30 * time.Second
	serveMinWarmupTimeout     = 500 * time.Millisecond
)

type serveHooks struct {
	onReady func(dataAddr, adminAddr string)
}

type serveOptions struct {
	listenOverride      string
	adminListenOverride string
	allowPublicBind     bool
	logFormat           string
	vaultPath           string
	nodeFragments       []string
	hooks               *serveHooks
}

func runServe(ctx context.Context, args []string, stdout, stderr io.Writer, hooks *serveHooks) int {
	specs := map[string]flagSpec{
		"mesh":              {kind: flagKindValue},
		"config":            {kind: flagKindValue},
		"c":                 {kind: flagKindValue},
		"vault":             {kind: flagKindValue},
		"node-fragment":     {kind: flagKindValue},
		"listen":            {kind: flagKindValue},
		"admin-listen":      {kind: flagKindValue},
		"allow-public-bind": {kind: flagKindBool},
		"log-format":        {kind: flagKindValue},
		"h":                 {kind: flagKindBool},
		"help":              {kind: flagKindBool},
	}

	norm, err := normalizeArgs(args, specs)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "error [CLI-FLAGS]: %v\n", err)
		return exitError
	}

	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var meshFlag, configFlag, shortConfigFlag string
	var nodeFragments stringSliceFlag
	var opts serveOptions
	opts.hooks = hooks

	fs.StringVar(&meshFlag, "mesh", "", "path to mesh.yaml")
	fs.StringVar(&configFlag, "config", "", "alias for --mesh")
	fs.StringVar(&shortConfigFlag, "c", "", "short alias for --mesh")
	fs.StringVar(&opts.vaultPath, "vault", "", "optional path to verified Golden Vault JSON baseline")
	fs.Var(&nodeFragments, "node-fragment", "repeatable path to magic-box-node/v1 node fragment YAML")
	fs.StringVar(&opts.listenOverride, "listen", "", "override network.listen_data_plane")
	fs.StringVar(&opts.adminListenOverride, "admin-listen", "", "override network.listen_admin")
	fs.BoolVar(&opts.allowPublicBind, "allow-public-bind", false, "CLI half of TRAP-08 public-bind double-lock")
	fs.StringVar(&opts.logFormat, "log-format", "text", "structured log format: text|json")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printServeUsage(stdout)
			return exitOK
		}
		_, _ = fmt.Fprintf(stderr, "error [CLI-FLAGS]: %v\n", parseErr)
		return exitError
	}

	opts.logFormat = strings.ToLower(strings.TrimSpace(opts.logFormat))
	if opts.logFormat != "text" && opts.logFormat != "json" {
		_, _ = fmt.Fprintf(stderr, "error [CLI-FLAGS]: unsupported --log-format %q (expected text or json)\n", opts.logFormat)
		return exitError
	}
	opts.nodeFragments = append([]string(nil), nodeFragments...)

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), true)
	if pathErr != nil {
		_, _ = fmt.Fprintf(stderr, "error [CLI-ARGS]: %v\n", pathErr)
		return exitError
	}

	cfg, loadErr := planner.LoadConfigWithFragments(meshPath, opts.nodeFragments)
	if loadErr != nil {
		_, _ = fmt.Fprintf(stderr, "error [MESH-LOAD]: %v\n", loadErr)
		return exitError
	}

	if serveErr := serveConfig(ctx, cfg, meshPath, opts, stderr); serveErr != nil {
		_, _ = fmt.Fprintf(stderr, "error [MESH-SERVE]: %v\n", serveErr)
		return exitError
	}
	return exitOK
}

func newServeLogger(format string, stderr io.Writer) *slog.Logger {
	handlerOpts := &slog.HandlerOptions{Level: slog.LevelInfo}
	if format == "json" {
		return slog.New(slog.NewJSONHandler(stderr, handlerOpts))
	}
	return slog.New(slog.NewTextHandler(stderr, handlerOpts))
}

func serveConfig(ctx context.Context, cfg *planner.MeshConfig, meshPath string, opts serveOptions, stderr io.Writer) error {
	logger := newServeLogger(opts.logFormat, stderr)

	effectiveDataListen := strings.TrimSpace(cfg.Network.ListenDataPlane)
	if override := strings.TrimSpace(opts.listenOverride); override != "" {
		effectiveDataListen = override
	}
	effectiveAdminListen := strings.TrimSpace(cfg.Network.ListenAdmin)
	if override := strings.TrimSpace(opts.adminListenOverride); override != "" {
		effectiveAdminListen = override
	}

	// Classify and enforce TRAP-08 double-lock on the effective data/admin sockets first.
	dataClass, adminClass, bindWarnings, bindErr := validateServeBindSecurity(
		cfg,
		effectiveDataListen,
		effectiveAdminListen,
		opts.allowPublicBind,
	)
	if bindErr != nil {
		return bindErr
	}

	// Run full MESH-GUARD-01..10 feasibility gate against cfg (using a non-colliding
	// placeholder port only for static validation when an ephemeral :0 port is requested).
	validateCfg := *cfg
	if dataClass.Port > 0 {
		validateCfg.Network.ListenDataPlane = effectiveDataListen
	} else {
		p := "18080"
		if adminClass.Port == 18080 {
			p = "18081"
		}
		validateCfg.Network.ListenDataPlane = net.JoinHostPort(dataClass.Host, p)
	}
	if adminClass.Port > 0 {
		validateCfg.Network.ListenAdmin = effectiveAdminListen
	} else {
		p := "19090"
		if dataClass.Port == 19090 {
			p = "19091"
		}
		validateCfg.Network.ListenAdmin = net.JoinHostPort(adminClass.Host, p)
	}

	violations := planner.Validate(&validateCfg)
	var errViolations []string
	for _, v := range violations {
		if v.Severity == planner.SeverityError {
			errViolations = append(errViolations, fmt.Sprintf("%s [%s]: %s", v.Code, v.Scope, v.Message))
		}
	}
	if len(errViolations) > 0 {
		return fmt.Errorf("refusing to start infeasible mesh config %q (%d validation error(s)): %s",
			cfg.Metadata.Name, len(errViolations), strings.Join(errViolations, "; "))
	}

	// Optional Golden Vault baseline verification at boot (fail-closed on tamper or drift).
	var activeVaultSHA string
	if vaultPath := strings.TrimSpace(opts.vaultPath); vaultPath != "" {
		vault, loadVaultErr := recovery.LoadGoldenVault(vaultPath)
		if loadVaultErr != nil {
			return fmt.Errorf("load golden vault baseline %q: %w", vaultPath, loadVaultErr)
		}
		if verifyErr := recovery.VerifyGoldenVaultAgainstConfig(vault, cfg); verifyErr != nil {
			return fmt.Errorf("golden vault baseline %q verification failed: %w", vaultPath, verifyErr)
		}
		activeVaultSHA = vault.VaultSHA256
	}

	for _, warn := range bindWarnings {
		logger.Warn("public/non-loopback bind override active", "detail", warn)
	}

	// Composition root: telemetry scraper, circuit breaker manager, canary controller, L7 router.
	sliceIDs := collectSliceIDs(cfg.Pools)

	var breakerOpts []breaker.Option
	if topo := breaker.SliceTopologyFromPools(cfg.Pools); len(topo) > 0 {
		breakerOpts = append(breakerOpts, breaker.WithSliceTopology(topo))
	}
	if cfg.CircuitBreaker.HalfOpenProbe.Enabled == nil || *cfg.CircuitBreaker.HalfOpenProbe.Enabled {
		targets := breaker.ProbeTargetsFromConfig(cfg)
		if len(targets) > 0 {
			breakerOpts = append(breakerOpts, breaker.WithProbeTargets(targets))
		}
	}
	breakers := breaker.NewManager(cfg.CircuitBreaker, sliceIDs, breakerOpts...)

	var markReadyCallback atomic.Pointer[func()]
	var scraperRef atomic.Pointer[telemetry.Scraper]
	scraper := telemetry.NewScraper(
		cfg.Telemetry,
		cfg.Pools,
		telemetry.WithNetworkPolicy(cfg.Network.AllowedCIDRs, cfg.Network.AllowedEgressDomains),
		telemetry.WithOnSnapshot(func(snap telemetry.SliceMetricsSnapshot) {
			var inFlight int64
			if sc := scraperRef.Load(); sc != nil {
				inFlight = sc.LocalInFlight(snap.SliceID)
			}
			breakers.ObserveTelemetry(snap.SliceID, breaker.TelemetrySample{
				ScrapeOK:       snap.ScrapeOK,
				KVUsage:        snap.KVUsage,
				ActiveInFlight: inFlight,
				ScrapeSeq:      snap.ScrapeSeq,
				ObservedAt:     snap.ObservedAt,
			})
			if snap.ScrapeOK {
				if fnPtr := markReadyCallback.Load(); fnPtr != nil && *fnPtr != nil {
					(*fnPtr)()
				}
			}
		}),
	)
	scraperRef.Store(scraper)

	canaries := canary.NewController(cfg.Canary)
	recMgr := recovery.NewTierManager(cfg, nil)
	if activeVaultSHA != "" {
		recMgr.SetActiveVaultSHA256(activeVaultSHA)
	}

	rtr, rtrErr := router.NewRouter(router.Dependencies{
		Config:             cfg,
		ConfigPath:         meshPath,
		NodeFragments:      opts.nodeFragments,
		Metrics:            scraper,
		Breakers:           breakers,
		Canaries:           canaries,
		Recovery:           recMgr,
		OnSliceSleepChange: scraper.SetSliceSleeping,
	})
	if rtrErr != nil {
		_ = canaries.Close()
		_ = breakers.Close()
		_ = scraper.Close()
		return fmt.Errorf("initialize router: %w", rtrErr)
	}
	readyFn := rtr.MarkReady
	markReadyCallback.Store(&readyFn)

	// Bind physically separate Data Plane and Admin Plane TCP listeners before launching goroutines.
	var lc net.ListenConfig
	dataLn, dataListenErr := lc.Listen(ctx, "tcp", effectiveDataListen)
	if dataListenErr != nil {
		_ = rtr.Close()
		_ = canaries.Close()
		_ = breakers.Close()
		_ = scraper.Close()
		return fmt.Errorf("listen data plane %q: %w", effectiveDataListen, dataListenErr)
	}

	adminLn, adminListenErr := lc.Listen(ctx, "tcp", effectiveAdminListen)
	if adminListenErr != nil {
		_ = dataLn.Close()
		_ = rtr.Close()
		_ = canaries.Close()
		_ = breakers.Close()
		_ = scraper.Close()
		return fmt.Errorf("listen admin plane %q: %w", effectiveAdminListen, adminListenErr)
	}

	sigCtx, stopSignals := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stopSignals()

	sighupCh := make(chan os.Signal, 1)
	signal.Notify(sighupCh, syscall.SIGHUP)
	defer signal.Stop(sighupCh)

	// Derive a non-canceled subsystem context so TRAP-10 teardown runs in strict deterministic
	// order after dataSrv.Shutdown finishes draining active SSE streams.
	subCtx, subCancel := context.WithCancel(context.WithoutCancel(ctx))

	scraper.Start(subCtx)
	breakers.Start(subCtx)
	canaries.Start(subCtx)
	rtr.Start(subCtx)

	// Perform initial warmup telemetry scrape before marking router ready.
	// When active Prometheus targets exist, stay LOADING (503 on /readyz) until >= 1 slice
	// responds cleanly (either during warmup or once background scraping succeeds).
	telemetryEnabled := cfg.Telemetry.Enabled == nil || *cfg.Telemetry.Enabled
	activeScrapeTargets := countActiveScrapeSlices(cfg.Pools)
	if !telemetryEnabled || activeScrapeTargets == 0 {
		rtr.MarkReady()
	} else {
		warmupTimeout := time.Duration(cfg.Telemetry.ScrapeTimeoutMs) * time.Millisecond
		if warmupTimeout < serveMinWarmupTimeout {
			warmupTimeout = serveMinWarmupTimeout
		}
		warmupCtx, warmupCancel := context.WithTimeout(sigCtx, warmupTimeout)
		scraper.ScrapeOnce(warmupCtx)
		warmupCancel()

		healthyScrapes := 0
		for _, snap := range scraper.SnapshotAll() {
			if snap.ScrapeOK {
				healthyScrapes++
			}
		}
		if healthyScrapes > 0 {
			rtr.MarkReady()
		} else {
			logger.Warn("initial telemetry warmup observed 0 healthy slices; remaining LOADING (/readyz=503) until a slice scrapes cleanly",
				"active_targets", activeScrapeTargets,
			)
		}
	}

	// Two physically separate http.Server instances (TRAP-08).
	// WriteTimeout is intentionally unset on dataSrv so long SSE streams are never severed.
	dataSrv := &http.Server{
		Handler:           rtr.DataHandler(),
		ReadHeaderTimeout: serveReadHeaderTimeout,
		IdleTimeout:       serveDataIdleTimeout,
	}
	adminSrv := &http.Server{
		Handler:           rtr.AdminHandler(),
		ReadHeaderTimeout: serveReadHeaderTimeout,
		ReadTimeout:       serveAdminReadTimeout,
		WriteTimeout:      serveAdminWriteTimeout,
		IdleTimeout:       serveAdminIdleTimeout,
		MaxHeaderBytes:    serveAdminMaxHeaderBytes,
	}

	errCh := make(chan error, 2)
	var srvWG sync.WaitGroup
	srvWG.Add(2)

	go func() {
		defer srvWG.Done()
		if serveErr := dataSrv.Serve(dataLn); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- fmt.Errorf("data plane server failed: %w", serveErr)
		}
	}()

	go func() {
		defer srvWG.Done()
		if serveErr := adminSrv.Serve(adminLn); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- fmt.Errorf("admin plane server failed: %w", serveErr)
		}
	}()

	logger.Info("magic-box-mesh ready",
		"version", version.Version,
		"mesh", cfg.Metadata.Name,
		"cluster_id", cfg.Metadata.ClusterID,
		"data_listen", dataLn.Addr().String(),
		"admin_listen", adminLn.Addr().String(),
		"slices", len(sliceIDs),
		"operational_state", string(rtr.OperationalState()),
		"active_vault_sha256", activeVaultSHA,
	)

	if opts.hooks != nil && opts.hooks.onReady != nil {
		opts.hooks.onReady(dataLn.Addr().String(), adminLn.Addr().String())
	}

	var runErr error
	for {
		select {
		case <-sighupCh:
			if strings.TrimSpace(meshPath) == "" {
				logger.Warn("SIGHUP received but no mesh config path is set; skipping reload")
				continue
			}
			newCfg, loadErr := planner.LoadConfigWithFragments(meshPath, opts.nodeFragments)
			if loadErr != nil {
				logger.Error("SIGHUP reload failed to load config; keeping active snapshot", "path", meshPath, "error", loadErr)
				continue
			}
			if reloadErr := rtr.Reload(newCfg); reloadErr != nil {
				logger.Error("SIGHUP reload rejected invalid config; keeping active snapshot", "path", meshPath, "error", reloadErr)
				continue
			}
			logger.Info("SIGHUP zero-downtime config reload succeeded",
				"path", meshPath,
				"mesh", newCfg.Metadata.Name,
				"slices", len(collectSliceIDs(newCfg.Pools)),
			)
		case <-sigCtx.Done():
			logger.Info("shutdown signal received; starting TRAP-10 graceful drain", "mesh", cfg.Metadata.Name)
			goto shutdown
		case runErr = <-errCh:
			logger.Error("HTTP server error triggered shutdown", "error", runErr)
			goto shutdown
		}
	}

shutdown:

	// TRAP-10 strict teardown order:
	// 1. rtr.BeginDrain()
	// 2. dataSrv.Shutdown(drainCtx)
	// 3. adminSrv.Shutdown(adminCtx)
	// 4. rtr.Close() -> canaries.Close() -> breakers.Close() -> scraper.Close()
	rtr.BeginDrain()

	drainTimeout := time.Duration(cfg.Routing.ShutdownDrainTimeoutMs) * time.Millisecond
	if drainTimeout <= 0 {
		drainTimeout = serveDefaultDrainTimeout
	}
	drainCtx, drainCancel := context.WithTimeout(context.WithoutCancel(ctx), drainTimeout)
	if shutdownErr := dataSrv.Shutdown(drainCtx); shutdownErr != nil {
		logger.Warn("data plane graceful shutdown timed out; forcing close", "error", shutdownErr)
		_ = dataSrv.Close()
	}
	drainCancel()

	adminCtx, adminCancel := context.WithTimeout(context.WithoutCancel(ctx), serveAdminShutdownTimeout)
	if shutdownErr := adminSrv.Shutdown(adminCtx); shutdownErr != nil {
		logger.Warn("admin plane graceful shutdown timed out; forcing close", "error", shutdownErr)
		_ = adminSrv.Close()
	}
	adminCancel()

	srvWG.Wait()
	subCancel()

	_ = rtr.Close()
	_ = canaries.Close()
	_ = breakers.Close()
	_ = scraper.Close()

	logger.Info("magic-box-mesh shutdown complete", "mesh", cfg.Metadata.Name)
	return runErr
}

func collectSliceIDs(pools []planner.PoolConfig) []string {
	seen := make(map[string]struct{})
	var ids []string
	for _, p := range pools {
		for _, sl := range p.Slices {
			if sl.SliceID == "" {
				continue
			}
			if _, ok := seen[sl.SliceID]; ok {
				continue
			}
			seen[sl.SliceID] = struct{}{}
			ids = append(ids, sl.SliceID)
		}
	}
	return ids
}

func countActiveScrapeSlices(pools []planner.PoolConfig) int {
	n := 0
	for _, p := range pools {
		for _, sl := range p.Slices {
			if sl.ResidencyPolicy == planner.ResidencyWarmStandbyL1 || sl.ResidencyPolicy == planner.ResidencyColdStandbyL2 {
				continue
			}
			if sl.TelemetryAdapter != "" && sl.TelemetryAdapter != planner.AdapterPassiveOnly {
				n++
			}
		}
	}
	return n
}

func classifyServeListenAddr(raw string) (planner.AddrClassification, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return planner.AddrClassification{}, errors.New("listen address is empty")
	}

	host, portStr, err := net.SplitHostPort(trimmed)
	if err != nil {
		return planner.AddrClassification{}, fmt.Errorf("invalid listen address %q: %w", raw, err)
	}

	port, err := strconv.Atoi(portStr)
	if err != nil || port < 0 || port > 65535 {
		return planner.AddrClassification{}, fmt.Errorf("invalid listen port %q in %q: must be 0..65535", portStr, raw)
	}

	if port > 0 {
		return planner.ClassifyListenAddr(trimmed)
	}

	// Port 0 requests an OS-assigned ephemeral port; reuse planner's IP classification
	// by probing with a valid placeholder port so IPv4-mapped IPv6, empty hosts, and
	// link-local addresses follow identical normalization rules.
	cls, err := planner.ClassifyListenAddr(net.JoinHostPort(host, "1"))
	if err != nil {
		return planner.AddrClassification{}, err
	}
	cls.Raw = trimmed
	cls.Port = 0
	return cls, nil
}

func validateServeBindSecurity(
	cfg *planner.MeshConfig,
	dataAddr string,
	adminAddr string,
	allowPublicFlag bool,
) (planner.AddrClassification, planner.AddrClassification, []string, error) {
	dataClass, dataErr := classifyServeListenAddr(dataAddr)
	if dataErr != nil {
		return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf("invalid data-plane listen address: %w", dataErr)
	}

	adminClass, adminErr := classifyServeListenAddr(adminAddr)
	if adminErr != nil {
		return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf("invalid admin-plane listen address: %w", adminErr)
	}

	if dataClass.Port > 0 && adminClass.Port > 0 && dataClass.IP == adminClass.IP && dataClass.Port == adminClass.Port {
		return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf(
			"data plane (%s) and admin plane (%s) cannot share the same socket",
			dataClass.Raw, adminClass.Raw,
		)
	}

	privateRequired := planner.IsPrivateBindRequired(cfg)
	var warnings []string

	switch dataClass.Class {
	case planner.AddrClassLinkLocal:
		return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf(
			"refusing unsafe link-local data-plane bind %q (%s)",
			dataClass.Raw, dataClass.Class,
		)
	case planner.AddrClassWildcardPublic, planner.AddrClassPublicRoutable:
		if privateRequired || !cfg.Network.AllowPublicBind || !allowPublicFlag {
			return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf(
				"TRAP-08 double-lock rejected public/wildcard data-plane bind %q (%s): requires YAML (require_private_bind: false AND allow_public_bind: true) AND CLI --allow-public-bind",
				dataClass.Raw, dataClass.Class,
			)
		}
		warnings = append(warnings, fmt.Sprintf("data plane bound to public/wildcard address %s (%s) via double-lock", dataClass.Raw, dataClass.Class))
	}

	switch adminClass.Class {
	case planner.AddrClassLoopback:
		// Loopback admin bind is always allowed.
	case planner.AddrClassLinkLocal:
		return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf(
			"refusing unsafe link-local admin-plane bind %q (%s)",
			adminClass.Raw, adminClass.Class,
		)
	case planner.AddrClassTailscaleCGNAT, planner.AddrClassTailscaleULA, planner.AddrClassRFC1918, planner.AddrClassPrivateULA:
		if !cfg.Network.AllowPrivateAdmin {
			return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf(
				"non-loopback private admin-plane bind %q (%s) requires network.allow_private_admin: true",
				adminClass.Raw, adminClass.Class,
			)
		}
		warnings = append(warnings, fmt.Sprintf("admin plane bound to non-loopback private address %s (%s)", adminClass.Raw, adminClass.Class))
	case planner.AddrClassWildcardPublic, planner.AddrClassPublicRoutable:
		if privateRequired || !cfg.Network.AllowPublicBind || !cfg.Network.AllowPublicAdmin || !allowPublicFlag {
			return planner.AddrClassification{}, planner.AddrClassification{}, nil, fmt.Errorf(
				"TRAP-08 double-lock rejected public/wildcard admin-plane bind %q (%s): keep admin on loopback or set YAML (require_private_bind: false, allow_public_bind: true, allow_public_admin: true) AND CLI --allow-public-bind",
				adminClass.Raw, adminClass.Class,
			)
		}
		warnings = append(warnings, fmt.Sprintf("admin plane bound to public/wildcard address %s (%s) via double-lock", adminClass.Raw, adminClass.Class))
	}

	return dataClass, adminClass, warnings, nil
}

func printServeUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh serve [--mesh <mesh.yaml>] [--vault <vault.json>] [--node-fragment <frag.yaml> ...] [--listen <ip:port>] [--admin-listen <ip:port>] [--allow-public-bind] [--log-format text|json]
  magic-box-mesh serve <mesh.yaml> [--vault <vault.json>] [--node-fragment <frag.yaml> ...] [--listen <ip:port>] [--admin-listen <ip:port>] [--log-format text|json]

Flags:
  --mesh, --config, -c <path>   Path to mesh.yaml configuration file
  --vault <path>                Optional Golden Vault JSON baseline verified fail-closed at boot
  --node-fragment <path>        Repeatable magic-box-node/v1 fragment YAML to merge into mesh
  --listen <ip:port>            Override network.listen_data_plane
  --admin-listen <ip:port>      Override network.listen_admin
  --allow-public-bind           CLI half of TRAP-08 public-bind double-lock
  --log-format <text|json>      Structured operational log format on stderr (default: text)
`)
}
