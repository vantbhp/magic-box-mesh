// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

const (
	defaultHealthcheckURL     = "http://127.0.0.1:9090/healthz"
	defaultHealthcheckTimeout = 2 * time.Second
	maxHealthcheckDrainBytes  = 64 << 10
)

type healthcheckData struct {
	URL        string `json:"url"`
	StatusCode int    `json:"status_code"`
	Healthy    bool   `json:"healthy"`
	DurationMs int64  `json:"duration_ms"`
}

func runHealthcheck(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"url":        {kind: flagKindValue},
		"timeout":    {kind: flagKindValue},
		"bearer-env": {kind: flagKindValue},
		"json":       {kind: flagKindBool},
		"h":          {kind: flagKindBool},
		"help":       {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("healthcheck", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh healthcheck --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("healthcheck", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var urlFlag string
	var bearerEnvFlag string
	var timeout time.Duration
	var jsonOut bool

	fs.StringVar(&urlFlag, "url", "", "health endpoint URL (default: http://127.0.0.1:9090/healthz)")
	fs.StringVar(&bearerEnvFlag, "bearer-env", "", "optional environment variable name holding a Bearer token")
	fs.DurationVar(&timeout, "timeout", defaultHealthcheckTimeout, "HTTP probe timeout")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printHealthcheckUsage(stdout)
			return exitOK
		}
		return emitCLIError("healthcheck", "", false, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh healthcheck --help'", stdout, stderr)
	}

	if timeout <= 0 {
		return emitCLIError("healthcheck", "", false, jsonOut, "CLI-FLAGS", fmt.Sprintf("--timeout must be > 0, got %s", timeout), "Pass a positive duration such as --timeout 2s", stdout, stderr)
	}

	targetURL := strings.TrimSpace(urlFlag)
	if fs.NArg() > 1 {
		return emitCLIError("healthcheck", "", false, jsonOut, "CLI-ARGS", fmt.Sprintf("expected at most 1 positional URL, got %d", fs.NArg()), "Run 'magic-box-mesh healthcheck --url http://127.0.0.1:9090/healthz'", stdout, stderr)
	}
	if fs.NArg() == 1 {
		posURL := strings.TrimSpace(fs.Arg(0))
		if targetURL != "" && targetURL != posURL {
			return emitCLIError("healthcheck", "", false, jsonOut, "CLI-ARGS", fmt.Sprintf("conflicting URLs provided: %q vs %q", targetURL, posURL), "Pass --url <url> or a single positional URL", stdout, stderr)
		}
		targetURL = posURL
	}
	if targetURL == "" {
		targetURL = defaultHealthcheckURL
	}

	parsedURL, urlErr := url.Parse(targetURL)
	if urlErr != nil || (parsedURL.Scheme != "http" && parsedURL.Scheme != "https") || parsedURL.Hostname() == "" {
		return emitCLIError("healthcheck", "", false, jsonOut, "HEALTHCHECK-URL", fmt.Sprintf("invalid healthcheck URL %q (must be http:// or https:// with host)", targetURL), "Provide a valid http:// or https:// endpoint URL", stdout, stderr)
	}

	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	tr := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout: timeout,
		}).DialContext,
		ResponseHeaderTimeout: timeout,
		DisableCompression:    true,
		DisableKeepAlives:     true,
	}
	defer tr.CloseIdleConnections()

	client := &http.Client{
		Transport: tr,
		Timeout:   timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}

	req, reqErr := http.NewRequestWithContext(reqCtx, http.MethodGet, targetURL, nil)
	if reqErr != nil {
		return emitCLIError("healthcheck", "", false, jsonOut, "HEALTHCHECK-REQ", reqErr.Error(), "Verify the target healthcheck URL", stdout, stderr)
	}
	req.Header.Set("User-Agent", "magic-box-mesh-healthcheck")
	if envName := strings.TrimSpace(bearerEnvFlag); envName != "" {
		if token := strings.TrimSpace(os.Getenv(envName)); token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
	}

	start := time.Now()
	resp, doErr := client.Do(req) //nolint:gosec // Healthcheck intentionally probes an operator-configured URL with redirects strictly disabled (TRAP-14).
	elapsedMs := time.Since(start).Milliseconds()
	if doErr != nil {
		return emitCLIError("healthcheck", "", false, jsonOut, "HEALTHCHECK-ERR", fmt.Sprintf("healthcheck request to %s failed: %v", targetURL, doErr), "Verify magic-box-mesh is running and reachable on the healthz socket", stdout, stderr)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxHealthcheckDrainBytes))
	_ = resp.Body.Close()

	data := healthcheckData{
		URL:        targetURL,
		StatusCode: resp.StatusCode,
		Healthy:    resp.StatusCode == http.StatusOK,
		DurationMs: elapsedMs,
	}

	if resp.StatusCode == http.StatusOK {
		if jsonOut {
			env := buildEnvelope("healthcheck", "", false, nil, data, false)
			if writeErr := writeEnvelope(stdout, env); writeErr != nil {
				_, _ = fmt.Fprintf(stderr, "error: encode healthcheck JSON: %v\n", writeErr)
				return exitError
			}
			return exitOK
		}
		_, _ = fmt.Fprintf(stdout, "OK %d %s (%dms)\n", resp.StatusCode, targetURL, elapsedMs)
		return exitOK
	}

	reason := fmt.Sprintf("healthcheck returned HTTP %d (expected 200)", resp.StatusCode)
	if resp.StatusCode >= 300 && resp.StatusCode <= 399 {
		reason = fmt.Sprintf("healthcheck blocked HTTP %d redirect (expected 200; redirects are disabled)", resp.StatusCode)
	}

	if jsonOut {
		env := buildEnvelope(
			"healthcheck",
			"",
			false,
			[]cliDiagnostic{errorDiagnostic("HEALTHCHECK-FAIL", targetURL, reason, "Point --url directly to the local /healthz or /readyz endpoint")},
			data,
			true,
		)
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode healthcheck JSON: %v\n", writeErr)
		}
		return exitError
	}

	_, _ = fmt.Fprintf(stderr, "FAIL %s: %s\n", targetURL, reason)
	return exitError
}

func printHealthcheckUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh healthcheck --url http://127.0.0.1:9090/healthz [--timeout 2s] [--bearer-env ENV_VAR] [--json]

Flags:
  --url <url>           HTTP/HTTPS liveness probe URL (default: http://127.0.0.1:9090/healthz)
  --timeout <duration>  Request timeout (default: 2s)
  --bearer-env <name>   Optional environment variable holding Bearer token for Authorization header
  --json                Emit universal CLI JSON envelope to stdout
`)
}
