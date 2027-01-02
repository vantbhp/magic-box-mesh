// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"regexp"
	"slices"
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
	"github.com/vantbhp/magic-box-mesh/internal/router"
	"github.com/vantbhp/magic-box-mesh/internal/telemetry"
)

const (
	defaultTopAdminURL     = "http://127.0.0.1:9090"
	defaultTopAdminKeyEnv  = "MAGIC_BOX_ADMIN_API_KEY" //nolint:gosec // Environment variable name constant, not a credential.
	defaultTopInterval     = 1 * time.Second
	defaultTopHTTPTimeout  = 5 * time.Second
	maxTopStateBodyBytes   = 4 << 20
	maxTopActionErrorBytes = 64 << 10
)

var topEnvVarRE = regexp.MustCompile(`^[A-Z_][A-Z0-9_]{1,63}$`)

type topKey uint8

const (
	topKeyNone topKey = iota
	topKeyUp
	topKeyDown
	topKeyDrain
	topKeyResetBreaker
	topKeyReload
	topKeyQuit
)

type topStateSnapshot struct {
	MeshName          string                                    `json:"mesh_name"`
	ClusterID         string                                    `json:"cluster_id"`
	OperationalState  router.OperationalState                   `json:"operational_state"`
	Draining          bool                                      `json:"draining"`
	ReloadCount       int64                                     `json:"reload_count"`
	Stats             router.ProxyStats                         `json:"stats"`
	PrefixCacheBlocks int                                       `json:"prefix_cache_blocks"`
	Slices            map[string]telemetry.SliceMetricsSnapshot `json:"slices"`
	Breakers          map[string]breaker.SliceBreakerStatus     `json:"breakers"`
	Residency         map[string]router.ResidencySliceStatus    `json:"residency"`
	TimestampUTC      string                                    `json:"timestamp_utc"`
}

func runTop(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"admin-url":     {kind: flagKindValue},
		"admin-key-env": {kind: flagKindValue},
		"interval":      {kind: flagKindValue},
		"once":          {kind: flagKindBool},
		"json":          {kind: flagKindBool},
		"h":             {kind: flagKindBool},
		"help":          {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("top", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh top --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("top", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		adminURL    string
		adminKeyEnv string
		interval    time.Duration
		once        bool
		jsonOut     bool
	)
	fs.StringVar(&adminURL, "admin-url", defaultTopAdminURL, "admin plane base URL")
	fs.StringVar(&adminKeyEnv, "admin-key-env", defaultTopAdminKeyEnv, "environment variable holding admin API key")
	fs.DurationVar(&interval, "interval", defaultTopInterval, "refresh polling interval")
	fs.BoolVar(&once, "once", false, "fetch once, render snapshot, and exit")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON output")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printTopUsage(stdout)
			return exitOK
		}
		return emitCLIError("top", "", false, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh top --help'", stdout, stderr)
	}

	if fs.NArg() > 0 {
		return emitCLIError("top", "", false, jsonOut, "CLI-ARGS", fmt.Sprintf("unexpected positional arguments: %v", fs.Args()), "Run 'magic-box-mesh top --help'", stdout, stderr)
	}
	if interval <= 0 {
		return emitCLIError("top", "", false, jsonOut, "CLI-FLAGS", fmt.Sprintf("--interval must be > 0, got %s", interval), "Pass a positive duration such as --interval 1s", stdout, stderr)
	}

	baseURL := strings.TrimRight(strings.TrimSpace(adminURL), "/")
	parsedURL, urlErr := url.Parse(baseURL)
	if urlErr != nil || (parsedURL.Scheme != "http" && parsedURL.Scheme != "https") || parsedURL.Hostname() == "" || parsedURL.User != nil {
		return emitCLIError("top", "", false, jsonOut, "TOP-URL", fmt.Sprintf("invalid --admin-url %q (must be http:// or https:// without credentials)", adminURL), "Pass e.g. --admin-url http://127.0.0.1:9090", stdout, stderr)
	}

	adminKeyEnv = strings.TrimSpace(adminKeyEnv)
	if adminKeyEnv != "" && !topEnvVarRE.MatchString(adminKeyEnv) {
		return emitCLIError("top", "", false, jsonOut, "TOP-AUTH-ENV",
			fmt.Sprintf("invalid --admin-key-env %q (must be an environment variable name matching ^[A-Z_][A-Z0-9_]{1,63}$, never a raw key)", adminKeyEnv),
			"Export the admin key in an environment variable and pass --admin-key-env MAGIC_BOX_ADMIN_API_KEY", stdout, stderr)
	}

	adminKey := ""
	if adminKeyEnv != "" {
		adminKey = strings.TrimSpace(os.Getenv(adminKeyEnv))
	}

	tr := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout: defaultTopHTTPTimeout,
		}).DialContext,
		ResponseHeaderTimeout: defaultTopHTTPTimeout,
		DisableCompression:    true,
	}
	defer tr.CloseIdleConnections()

	client := &http.Client{
		Transport: tr,
		Timeout:   defaultTopHTTPTimeout,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}

	// One-shot mode for CI, scripts, and automation.
	if once {
		state, fetchErr := fetchTopState(ctx, client, baseURL, adminKey)
		if fetchErr != nil {
			return emitCLIError("top", "", false, jsonOut, "TOP-FETCH", fetchErr.Error(), "Verify magic-box-mesh admin plane is reachable and admin API key env is set", stdout, stderr)
		}
		if jsonOut {
			env := buildEnvelope("top", state.MeshName, false, nil, state, false)
			if writeErr := writeEnvelope(stdout, env); writeErr != nil {
				_, _ = fmt.Fprintf(stderr, "error: encode top JSON: %v\n", writeErr)
				return exitError
			}
			return exitOK
		}
		renderTopScreen(stdout, state, -1, "", false, false)
		return exitOK
	}

	// Interactive mode.
	sigCtx, stopSignals := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stopSignals()

	isTTY := false
	if f, ok := stdin.(*os.File); ok {
		restore, rawOK := enableRawMode(f.Fd())
		if rawOK {
			isTTY = true
			defer restore()
		}
	}

	var keyCh <-chan topKey
	if stdin != nil && !jsonOut {
		ch := make(chan topKey, 16)
		keyCh = ch
		go readTopKeys(stdin, ch)
	}

	selectedIdx := 0
	statusMsg := ""
	var latest topStateSnapshot
	var sliceIDs []string

	refresh := func() {
		state, fetchErr := fetchTopState(sigCtx, client, baseURL, adminKey)
		if fetchErr != nil {
			statusMsg = "fetch error: " + fetchErr.Error()
			if jsonOut {
				_, _ = fmt.Fprintf(stderr, "error [TOP-FETCH]: %v\n", fetchErr)
			} else {
				renderTopScreen(stdout, latest, selectedIdx, statusMsg, true, isTTY)
			}
			return
		}
		latest = state
		sliceIDs = collectTopSliceIDs(state)
		if len(sliceIDs) == 0 {
			selectedIdx = 0
		} else if selectedIdx >= len(sliceIDs) {
			selectedIdx = len(sliceIDs) - 1
		}
		if jsonOut {
			enc := json.NewEncoder(stdout)
			enc.SetEscapeHTML(false)
			_ = enc.Encode(state)
			return
		}
		renderTopScreen(stdout, latest, selectedIdx, statusMsg, true, isTTY)
	}

	refresh()

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-sigCtx.Done():
			return exitOK
		case <-ticker.C:
			refresh()
		case key, ok := <-keyCh:
			if !ok {
				keyCh = nil
				continue
			}
			switch key {
			case topKeyQuit:
				return exitOK
			case topKeyDown:
				if len(sliceIDs) > 0 && selectedIdx < len(sliceIDs)-1 {
					selectedIdx++
				}
				renderTopScreen(stdout, latest, selectedIdx, statusMsg, true, isTTY)
			case topKeyUp:
				if selectedIdx > 0 {
					selectedIdx--
				}
				renderTopScreen(stdout, latest, selectedIdx, statusMsg, true, isTTY)
			case topKeyDrain:
				if len(sliceIDs) > 0 && selectedIdx < len(sliceIDs) {
					sid := sliceIDs[selectedIdx]
					actURL := fmt.Sprintf("%s/admin/v1/slice/%s/drain", baseURL, url.PathEscape(sid))
					if actErr := postTopAdminAction(sigCtx, client, actURL, adminKey, `{"wait":false,"reason":"top_tui_drain"}`); actErr != nil {
						statusMsg = fmt.Sprintf("drain %s failed: %v", sid, actErr)
					} else {
						statusMsg = fmt.Sprintf("drained slice %s", sid)
					}
					refresh()
				}
			case topKeyResetBreaker:
				if len(sliceIDs) > 0 && selectedIdx < len(sliceIDs) {
					sid := sliceIDs[selectedIdx]
					actURL := fmt.Sprintf("%s/admin/v1/breaker/%s/reset", baseURL, url.PathEscape(sid))
					if actErr := postTopAdminAction(sigCtx, client, actURL, adminKey, ""); actErr != nil {
						statusMsg = fmt.Sprintf("breaker reset %s failed: %v", sid, actErr)
					} else {
						statusMsg = fmt.Sprintf("reset breaker for %s", sid)
					}
					refresh()
				}
			case topKeyReload:
				actURL := baseURL + "/admin/v1/reload"
				if actErr := postTopAdminAction(sigCtx, client, actURL, adminKey, ""); actErr != nil {
					statusMsg = fmt.Sprintf("reload failed: %v", actErr)
				} else {
					statusMsg = "reloaded mesh configuration"
				}
				refresh()
			}
		}
	}
}

func fetchTopState(ctx context.Context, client *http.Client, baseURL, adminKey string) (topStateSnapshot, error) {
	stateURL := baseURL + "/admin/v1/state"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, stateURL, nil)
	if err != nil {
		return topStateSnapshot{}, fmt.Errorf("build state request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	if adminKey != "" {
		req.Header.Set(router.HeaderAdminAPIKey, adminKey)
	}

	resp, err := client.Do(req) //nolint:gosec // Operator-configured admin plane URL with redirects strictly disabled.
	if err != nil {
		return topStateSnapshot{}, fmt.Errorf("GET %s: %w", stateURL, err)
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxTopStateBodyBytes))
	if readErr != nil {
		return topStateSnapshot{}, fmt.Errorf("read %s response: %w", stateURL, readErr)
	}
	if resp.StatusCode != http.StatusOK {
		return topStateSnapshot{}, fmt.Errorf("GET %s returned HTTP %d: %s", stateURL, resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var state topStateSnapshot
	if decErr := json.Unmarshal(body, &state); decErr != nil {
		return topStateSnapshot{}, fmt.Errorf("decode %s JSON: %w", stateURL, decErr)
	}
	return state, nil
}

func postTopAdminAction(ctx context.Context, client *http.Client, targetURL, adminKey, jsonBody string) error {
	var bodyReader io.Reader
	if jsonBody != "" {
		bodyReader = strings.NewReader(jsonBody)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, targetURL, bodyReader)
	if err != nil {
		return fmt.Errorf("build action request: %w", err)
	}
	if jsonBody != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	if adminKey != "" {
		req.Header.Set(router.HeaderAdminAPIKey, adminKey)
	}

	resp, err := client.Do(req) //nolint:gosec // Operator-configured admin plane URL with redirects strictly disabled.
	if err != nil {
		return err
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxTopActionErrorBytes))
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return nil
}

func collectTopSliceIDs(state topStateSnapshot) []string {
	seen := make(map[string]struct{})
	for id := range state.Slices {
		seen[id] = struct{}{}
	}
	for id := range state.Breakers {
		seen[id] = struct{}{}
	}
	for id := range state.Residency {
		seen[id] = struct{}{}
	}
	ids := make([]string, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}

func renderTopScreen(
	w io.Writer,
	state topStateSnapshot,
	selectedIdx int,
	statusMsg string,
	interactive bool,
	clearScreen bool,
) {
	var buf bytes.Buffer
	if interactive && clearScreen {
		buf.WriteString("\x1b[H\x1b[2J")
	}

	opState := string(state.OperationalState)
	if opState == "" {
		opState = "UNKNOWN"
	}
	meshName := state.MeshName
	if meshName == "" {
		meshName = "-"
	}

	fmt.Fprintf(&buf, "magic-box-mesh top | mesh=%s state=%s reqs=%d active=%d 429=%d 503=%d fallbacks=%d\n",
		meshName,
		opState,
		state.Stats.TotalRequests,
		state.Stats.ActiveStreams,
		state.Stats.Rejected429,
		state.Stats.Rejected503,
		state.Stats.ModelFallbacks,
	)

	if len(state.Stats.PriorityShed429) > 0 {
		fmt.Fprintf(&buf, "priority_shed_429: realtime=%d standard=%d batch=%d | prefix_blocks=%d reloads=%d\n",
			state.Stats.PriorityShed429["realtime"],
			state.Stats.PriorityShed429["standard"],
			state.Stats.PriorityShed429["batch"],
			state.PrefixCacheBlocks,
			state.ReloadCount,
		)
	}
	buf.WriteByte('\n')

	tw := tabwriter.NewWriter(&buf, 0, 2, 2, ' ', 0)
	_, _ = fmt.Fprintln(tw, "SEL\tSLICE\tRESIDENCY\tBREAKER\tIN_FLIGHT\tPREFILL_TOK\tKV%\tTTFT_MS\tTBT_MS")

	sliceIDs := collectTopSliceIDs(state)
	for i, sid := range sliceIDs {
		marker := " "
		if interactive && i == selectedIdx {
			marker = ">"
		}

		resStr := "ACTIVE"
		if rSt, ok := state.Residency[sid]; ok && rSt.State != "" {
			resStr = string(rSt.State)
		}

		brkStr := "-"
		if bSt, ok := state.Breakers[sid]; ok && bSt.State != "" {
			brkStr = string(bSt.State)
			if bSt.Degraded {
				brkStr += "(DEG)"
			}
		}

		var inFlight, prefillTok int64
		kvStr := "-"
		ttftStr := "-"
		tbtStr := "-"
		if mSt, ok := state.Slices[sid]; ok {
			inFlight = mSt.LocalInFlight
			if inFlight == 0 && mSt.BaselineInFlight > 0 {
				inFlight = mSt.BaselineInFlight
			}
			prefillTok = mSt.LocalPrefillTokensInFlight
			if mSt.HasKVUsage && mSt.KVUsage >= 0 {
				kvStr = fmt.Sprintf("%.1f%%", mSt.KVUsage*100.0)
			}
			if mSt.ObservedTTFTMs > 0 {
				ttftStr = fmt.Sprintf("%.1f", mSt.ObservedTTFTMs)
			}
			if mSt.ObservedTBTMs > 0 {
				tbtStr = fmt.Sprintf("%.1f", mSt.ObservedTBTMs)
			}
		}

		_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\t%s\n",
			marker, sid, resStr, brkStr, inFlight, prefillTok, kvStr, ttftStr, tbtStr)
	}
	_ = tw.Flush()

	if statusMsg != "" {
		fmt.Fprintf(&buf, "\nstatus: %s\n", statusMsg)
	}
	if interactive {
		buf.WriteString("\nKeys: [j/k or Up/Down] select  [d] drain  [r] reset breaker  [R] reload  [q] quit\n")
	}

	_, _ = w.Write(buf.Bytes())
}

func readTopKeys(r io.Reader, out chan<- topKey) {
	defer close(out)
	buf := make([]byte, 32)
	for {
		n, err := r.Read(buf)
		chunk := buf[:n]
		for i := 0; i < len(chunk); i++ {
			b := chunk[i]
			switch {
			case b == 0x1b && i+2 < len(chunk) && chunk[i+1] == '[':
				switch chunk[i+2] {
				case 'A':
					out <- topKeyUp
				case 'B':
					out <- topKeyDown
				}
				i += 2
			case b == 'j':
				out <- topKeyDown
			case b == 'k':
				out <- topKeyUp
			case b == 'd':
				out <- topKeyDrain
			case b == 'r':
				out <- topKeyResetBreaker
			case b == 'R':
				out <- topKeyReload
			case b == 'q', b == 0x03:
				out <- topKeyQuit
				return
			}
		}
		if err != nil {
			return
		}
	}
}

func printTopUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh top [--admin-url http://127.0.0.1:9090] [--admin-key-env MAGIC_BOX_ADMIN_API_KEY] [--interval 1s] [--once] [--json]

Flags:
  --admin-url <url>        Admin plane base URL (default: http://127.0.0.1:9090)
  --admin-key-env <name>   Environment variable holding admin API key (default: MAGIC_BOX_ADMIN_API_KEY)
  --interval <duration>    Refresh polling interval (default: 1s)
  --once                   Fetch one snapshot, print output, and exit
  --json                   Emit machine-readable JSON (CLI envelope with --once)

Interactive Hotkeys:
  j / Down     Select next slice
  k / Up       Select previous slice
  d            Drain selected slice (POST /admin/v1/slice/{id}/drain)
  r            Reset breaker for selected slice (POST /admin/v1/breaker/{id}/reset)
  R            Hot-reload mesh configuration (POST /admin/v1/reload)
  q            Quit
`)
}
