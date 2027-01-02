// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/recovery"
	"github.com/vantbhp/magic-box-mesh/internal/router"
)

const (
	defaultRecoveryAdminURL   = "http://127.0.0.1:9090"
	defaultRecoveryAdminEnv   = "MAGIC_BOX_ADMIN_API_KEY" //nolint:gosec // Environment variable name constant, not a credential.
	defaultRecoveryTimeout    = 15 * time.Second
	maxRecoveryArtifactsBytes = 2 * 1024 * 1024
	maxRecoveryResponseBytes  = 1 * 1024 * 1024
)

func runRecovery(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printRecoveryUsage(stderr)
		return exitError
	}

	action := strings.ToLower(strings.TrimSpace(args[0]))
	subArgs := args[1:]

	switch action {
	case "-h", "--help", "help":
		printRecoveryUsage(stdout)
		return exitOK
	case "snapshot":
		return runRecoverySnapshot(subArgs, stdout, stderr)
	case "verify":
		return runRecoveryVerify(subArgs, stdout, stderr)
	case "rollback":
		return runRecoveryRollback(ctx, subArgs, stdout, stderr)
	default:
		wantJSON := hasJSONFlag(subArgs)
		return emitCLIError(
			"recovery",
			"",
			false,
			wantJSON,
			"CLI-RECOVERY-CMD",
			fmt.Sprintf("unknown recovery subcommand %q (expected snapshot, verify, or rollback)", args[0]),
			"Run 'magic-box-mesh recovery --help' to list recovery subcommands",
			stdout,
			stderr,
		)
	}
}

func runRecoverySnapshot(args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"mesh":          {kind: flagKindValue},
		"config":        {kind: flagKindValue},
		"c":             {kind: flagKindValue},
		"node-fragment": {kind: flagKindValue},
		"out":           {kind: flagKindValue},
		"o":             {kind: flagKindValue},
		"artifacts":     {kind: flagKindValue},
		"json":          {kind: flagKindBool},
		"h":             {kind: flagKindBool},
		"help":          {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("recovery snapshot", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh recovery snapshot --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("recovery snapshot", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		meshFlag        string
		configFlag      string
		shortConfigFlag string
		nodeFragments   stringSliceFlag
		outFlag         string
		shortOutFlag    string
		artifactsPath   string
		jsonOut         bool
	)
	fs.StringVar(&meshFlag, "mesh", "", "path to mesh.yaml")
	fs.StringVar(&configFlag, "config", "", "alias for --mesh")
	fs.StringVar(&shortConfigFlag, "c", "", "short alias for --mesh")
	fs.Var(&nodeFragments, "node-fragment", "repeatable path to magic-box-node/v1 fragment YAML")
	fs.StringVar(&outFlag, "out", "", "output path for Golden Vault JSON")
	fs.StringVar(&shortOutFlag, "o", "", "short alias for --out")
	fs.StringVar(&artifactsPath, "artifacts", "", "optional path to artifact digests JSON file")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printRecoverySnapshotUsage(stdout)
			return exitOK
		}
		return emitCLIError("recovery snapshot", "", false, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh recovery snapshot --help'", stdout, stderr)
	}

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), true)
	if pathErr != nil {
		return emitCLIError("recovery snapshot", "", false, jsonOut, "CLI-ARGS", pathErr.Error(), "Run 'magic-box-mesh recovery snapshot --help'", stdout, stderr)
	}

	outPath, outErr := resolveSingleOutPath(outFlag, shortOutFlag)
	if outErr != nil {
		return emitCLIError("recovery snapshot", "", false, jsonOut, "CLI-ARGS", outErr.Error(), "Pass --out <golden.vault.json>", stdout, stderr)
	}

	cfg, loadErr := planner.LoadConfigWithFragments(meshPath, nodeFragments)
	if loadErr != nil {
		return emitCLIError("recovery snapshot", "", false, jsonOut, "RECOVERY-LOAD", loadErr.Error(), "Fix mesh.yaml syntax or fragment paths before snapshotting", stdout, stderr)
	}

	canonYAML, canonErr := recovery.CanonicalMeshYAML(cfg)
	if canonErr != nil {
		return emitCLIError("recovery snapshot", cfg.Metadata.Name, false, jsonOut, "RECOVERY-CANONICAL", canonErr.Error(), "Ensure mesh configuration is valid", stdout, stderr)
	}

	var artifacts []recovery.ArtifactDigest
	if trimmedArt := strings.TrimSpace(artifactsPath); trimmedArt != "" {
		var artErr error
		artifacts, artErr = loadArtifactDigestsFile(trimmedArt)
		if artErr != nil {
			return emitCLIError("recovery snapshot", cfg.Metadata.Name, false, jsonOut, "RECOVERY-ARTIFACTS", artErr.Error(), "Provide a valid JSON array or {\"artifact_digests\": [...]} file", stdout, stderr)
		}
	}

	vault, vaultErr := recovery.CreateGoldenVault(canonYAML, artifacts, time.Now().UTC())
	if vaultErr != nil {
		return emitCLIError("recovery snapshot", cfg.Metadata.Name, false, jsonOut, "RECOVERY-VALIDATE", vaultErr.Error(), "Run 'magic-box-mesh validate --mesh <path>' to fix validation errors before snapshotting", stdout, stderr)
	}

	if saveErr := recovery.SaveGoldenVault(outPath, vault); saveErr != nil {
		return emitCLIError("recovery snapshot", vault.MeshName, false, jsonOut, "RECOVERY-WRITE", saveErr.Error(), "Verify output path permissions", stdout, stderr)
	}

	data := map[string]any{
		"out_path":           outPath,
		"schema_version":     vault.SchemaVersion,
		"mesh_name":          vault.MeshName,
		"cluster_id":         vault.ClusterID,
		"created_at_utc":     vault.CreatedAtUTC,
		"mesh_config_sha256": vault.MeshConfigSHA256,
		"vault_sha256":       vault.VaultSHA256,
		"artifact_count":     len(vault.ArtifactDigests),
	}

	if jsonOut {
		env := buildEnvelope("recovery snapshot", vault.MeshName, false, nil, data, false)
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode recovery snapshot JSON: %v\n", writeErr)
			return exitError
		}
		return exitOK
	}

	_, _ = fmt.Fprintf(stdout, "Golden Vault snapshot written to %s\n", outPath)
	_, _ = fmt.Fprintf(stdout, "  mesh_name:          %s\n", vault.MeshName)
	_, _ = fmt.Fprintf(stdout, "  cluster_id:         %s\n", vault.ClusterID)
	_, _ = fmt.Fprintf(stdout, "  mesh_config_sha256: %s\n", vault.MeshConfigSHA256)
	_, _ = fmt.Fprintf(stdout, "  vault_sha256:       %s\n", vault.VaultSHA256)
	_, _ = fmt.Fprintf(stdout, "  artifact_digests:   %d\n", len(vault.ArtifactDigests))
	return exitOK
}

func runRecoveryVerify(args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"vault":         {kind: flagKindValue},
		"mesh":          {kind: flagKindValue},
		"config":        {kind: flagKindValue},
		"c":             {kind: flagKindValue},
		"node-fragment": {kind: flagKindValue},
		"json":          {kind: flagKindBool},
		"h":             {kind: flagKindBool},
		"help":          {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("recovery verify", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh recovery verify --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("recovery verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		vaultPath       string
		meshFlag        string
		configFlag      string
		shortConfigFlag string
		nodeFragments   stringSliceFlag
		jsonOut         bool
	)
	fs.StringVar(&vaultPath, "vault", "", "path to Golden Vault JSON file")
	fs.StringVar(&meshFlag, "mesh", "", "optional path to live mesh.yaml for drift detection")
	fs.StringVar(&configFlag, "config", "", "alias for --mesh")
	fs.StringVar(&shortConfigFlag, "c", "", "short alias for --mesh")
	fs.Var(&nodeFragments, "node-fragment", "repeatable path to magic-box-node/v1 fragment YAML merged with --mesh")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printRecoveryVerifyUsage(stdout)
			return exitOK
		}
		return emitCLIError("recovery verify", "", false, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh recovery verify --help'", stdout, stderr)
	}

	vaultPath = strings.TrimSpace(vaultPath)
	if vaultPath == "" {
		return emitCLIError("recovery verify", "", false, jsonOut, "CLI-ARGS", "missing required --vault <vault.json> flag", "Run 'magic-box-mesh recovery verify --help'", stdout, stderr)
	}

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), false)
	if pathErr != nil {
		return emitCLIError("recovery verify", "", false, jsonOut, "CLI-ARGS", pathErr.Error(), "Run 'magic-box-mesh recovery verify --help'", stdout, stderr)
	}

	vault, loadErr := recovery.LoadGoldenVault(vaultPath)
	if loadErr != nil {
		return emitCLIError("recovery verify", "", false, jsonOut, "RECOVERY-VAULT-LOAD", loadErr.Error(), "Provide a valid magic-box-vault/v1 JSON file", stdout, stderr)
	}

	var liveYAML []byte
	if meshPath != "" {
		if len(nodeFragments) > 0 {
			liveCfg, fragErr := planner.LoadConfigWithFragments(meshPath, nodeFragments)
			if fragErr != nil {
				return emitCLIError("recovery verify", vault.MeshName, false, jsonOut, "RECOVERY-LIVE-LOAD", fragErr.Error(), "Verify live mesh.yaml and node fragment paths", stdout, stderr)
			}
			var canonErr error
			liveYAML, canonErr = recovery.CanonicalMeshYAML(liveCfg)
			if canonErr != nil {
				return emitCLIError("recovery verify", vault.MeshName, false, jsonOut, "RECOVERY-LIVE-LOAD", canonErr.Error(), "Verify live mesh configuration", stdout, stderr)
			}
		} else {
			var readErr error
			liveYAML, readErr = readLimitedFile(meshPath, planner.MaxConfigFileBytes)
			if readErr != nil {
				return emitCLIError("recovery verify", vault.MeshName, false, jsonOut, "RECOVERY-LIVE-LOAD", readErr.Error(), "Verify live mesh.yaml path is readable", stdout, stderr)
			}
		}
	}

	res, verifyErr := recovery.VerifyGoldenVault(vault, liveYAML)
	if verifyErr != nil {
		return emitCLIError("recovery verify", vault.MeshName, false, jsonOut, "RECOVERY-VERIFY", verifyErr.Error(), "Verify vault JSON integrity", stdout, stderr)
	}

	// Ensure embedded mesh YAML is also syntactically and physically valid (fail-closed).
	if !res.Tampered {
		if _, _, decErr := recovery.DecodeAndValidateMesh(vault); decErr != nil {
			res.Valid = false
			res.Tampered = true
			res.Reasons = append(res.Reasons, decErr.Error())
		}
	}

	var diags []cliDiagnostic
	if res.Tampered {
		diags = append(diags, errorDiagnostic(
			"RECOVERY-VAULT-TAMPERED",
			"vault",
			strings.Join(res.Reasons, "; "),
			"Do not rollback using a tampered Golden Vault; restore an untampered air-gapped snapshot",
		))
	} else if res.ConfigDrift {
		diags = append(diags, errorDiagnostic(
			"RECOVERY-CONFIG-DRIFT",
			"mesh",
			strings.Join(res.Reasons, "; "),
			"Run 'magic-box-mesh recovery rollback --vault <vault.json>' or re-snapshot approved config changes",
		))
	}

	if jsonOut {
		env := buildEnvelope("recovery verify", vault.MeshName, false, diags, res, !res.Valid)
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode recovery verify JSON: %v\n", writeErr)
			return exitError
		}
		return env.ExitCode
	}

	if res.Valid {
		_, _ = fmt.Fprintf(stdout, "PASS: Golden Vault verified (%s / %s)\n", vault.MeshName, vault.ClusterID)
		_, _ = fmt.Fprintf(stdout, "  vault_sha256:       %s\n", res.ActualVaultSHA256)
		_, _ = fmt.Fprintf(stdout, "  mesh_config_sha256: %s\n", res.ExpectedSHA256)
		if liveYAML != nil {
			_, _ = fmt.Fprintf(stdout, "  live_drift:         none\n")
		}
		return exitOK
	}

	_, _ = fmt.Fprintf(stderr, "FAIL: Golden Vault verification failed (tampered=%t config_drift=%t)\n", res.Tampered, res.ConfigDrift)
	_, _ = fmt.Fprintf(stderr, "  expected_sha256: %s\n", res.ExpectedSHA256)
	_, _ = fmt.Fprintf(stderr, "  actual_sha256:   %s\n", res.ActualSHA256)
	for _, reason := range res.Reasons {
		_, _ = fmt.Fprintf(stderr, "  reason: %s\n", reason)
	}
	return exitError
}

func runRecoveryRollback(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"admin-url":     {kind: flagKindValue},
		"admin-key-env": {kind: flagKindValue},
		"vault":         {kind: flagKindValue},
		"reason":        {kind: flagKindValue},
		"timeout":       {kind: flagKindValue},
		"json":          {kind: flagKindBool},
		"h":             {kind: flagKindBool},
		"help":          {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("recovery rollback", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh recovery rollback --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("recovery rollback", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		adminURL    string
		adminKeyEnv string
		vaultPath   string
		reason      string
		timeout     time.Duration
		jsonOut     bool
	)
	fs.StringVar(&adminURL, "admin-url", defaultRecoveryAdminURL, "admin plane base URL")
	fs.StringVar(&adminKeyEnv, "admin-key-env", defaultRecoveryAdminEnv, "environment variable holding admin API key")
	fs.StringVar(&vaultPath, "vault", "", "path to verified Golden Vault JSON file")
	fs.StringVar(&reason, "reason", "", "optional audit reason attached to rollback event")
	fs.DurationVar(&timeout, "timeout", defaultRecoveryTimeout, "HTTP request timeout")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printRecoveryRollbackUsage(stdout)
			return exitOK
		}
		return emitCLIError("recovery rollback", "", false, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh recovery rollback --help'", stdout, stderr)
	}

	if fs.NArg() > 0 {
		return emitCLIError("recovery rollback", "", false, jsonOut, "CLI-ARGS", fmt.Sprintf("unexpected positional arguments: %v", fs.Args()), "Run 'magic-box-mesh recovery rollback --help'", stdout, stderr)
	}
	if timeout <= 0 {
		return emitCLIError("recovery rollback", "", false, jsonOut, "CLI-FLAGS", fmt.Sprintf("--timeout must be > 0, got %s", timeout), "Pass a positive duration such as --timeout 15s", stdout, stderr)
	}

	vaultPath = strings.TrimSpace(vaultPath)
	if vaultPath == "" {
		return emitCLIError("recovery rollback", "", false, jsonOut, "CLI-ARGS", "missing required --vault <vault.json> flag", "Run 'magic-box-mesh recovery rollback --help'", stdout, stderr)
	}

	baseURL := strings.TrimRight(strings.TrimSpace(adminURL), "/")
	parsedURL, urlErr := url.Parse(baseURL)
	if urlErr != nil || (parsedURL.Scheme != "http" && parsedURL.Scheme != "https") || parsedURL.Hostname() == "" || parsedURL.User != nil {
		return emitCLIError("recovery rollback", "", false, jsonOut, "RECOVERY-URL",
			fmt.Sprintf("invalid --admin-url %q (must be http:// or https:// without inline credentials)", adminURL),
			"Pass e.g. --admin-url http://127.0.0.1:9090", stdout, stderr)
	}

	adminKeyEnv = strings.TrimSpace(adminKeyEnv)
	if adminKeyEnv != "" && !topEnvVarRE.MatchString(adminKeyEnv) {
		return emitCLIError("recovery rollback", "", false, jsonOut, "RECOVERY-AUTH-ENV",
			fmt.Sprintf("invalid --admin-key-env %q (must be an environment variable name matching ^[A-Z_][A-Z0-9_]{1,63}$, never a raw key)", adminKeyEnv),
			"Export the admin key in an environment variable and pass --admin-key-env MAGIC_BOX_ADMIN_API_KEY", stdout, stderr)
	}

	// Step 1: Fail-closed local cryptographic and physical validation BEFORE calling Admin API.
	vault, loadErr := recovery.LoadGoldenVault(vaultPath)
	if loadErr != nil {
		return emitCLIError("recovery rollback", "", false, jsonOut, "RECOVERY-VAULT-LOAD", loadErr.Error(), "Provide a valid magic-box-vault/v1 JSON file", stdout, stderr)
	}
	if _, _, decErr := recovery.DecodeAndValidateMesh(vault); decErr != nil {
		code := "RECOVERY-VAULT-INVALID"
		if errors.Is(decErr, recovery.ErrVaultTampered) {
			code = "RECOVERY-VAULT-TAMPERED"
		}
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, code,
			fmt.Sprintf("local pre-flight vault verification failed (rollback aborted): %v", decErr),
			"Verify Golden Vault integrity with 'magic-box-mesh recovery verify --vault <path>' before rollback", stdout, stderr)
	}

	payloadBytes, marshalErr := json.Marshal(vault)
	if marshalErr != nil {
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, "RECOVERY-ENCODE", marshalErr.Error(), "Retry rollback with a valid Golden Vault", stdout, stderr)
	}

	adminKey := ""
	if adminKeyEnv != "" {
		adminKey = strings.TrimSpace(os.Getenv(adminKeyEnv))
	}

	tr := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout: timeout,
		}).DialContext,
		ResponseHeaderTimeout: timeout,
		DisableCompression:    true,
	}
	defer tr.CloseIdleConnections()

	client := &http.Client{
		Transport: tr,
		Timeout:   timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}

	targetURL := baseURL + "/admin/v1/recovery/rollback"
	req, reqErr := http.NewRequestWithContext(ctx, http.MethodPost, targetURL, bytes.NewReader(payloadBytes))
	if reqErr != nil {
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, "RECOVERY-REQUEST", reqErr.Error(), "Check --admin-url syntax", stdout, stderr)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if adminKey != "" {
		req.Header.Set(router.HeaderAdminAPIKey, adminKey)
	}
	if trimmedReason := strings.TrimSpace(reason); trimmedReason != "" {
		req.Header.Set("X-MagicBox-Rollback-Reason", trimmedReason)
	}

	resp, doErr := client.Do(req) //nolint:gosec // Operator-configured admin plane URL with redirects strictly disabled.
	if doErr != nil {
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, "RECOVERY-HTTP",
			fmt.Sprintf("POST %s failed: %v", targetURL, doErr),
			"Verify magic-box-mesh admin plane is reachable", stdout, stderr)
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	respBody, readErr := io.ReadAll(io.LimitReader(resp.Body, maxRecoveryResponseBytes))
	if readErr != nil {
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, "RECOVERY-HTTP-READ", readErr.Error(), "Retry rollback request", stdout, stderr)
	}

	if resp.StatusCode != http.StatusOK {
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, "RECOVERY-REJECTED",
			fmt.Sprintf("POST %s returned HTTP %d: %s", targetURL, resp.StatusCode, strings.TrimSpace(string(respBody))),
			"Check admin API key and server validation logs", stdout, stderr)
	}

	var decoded map[string]any
	if decErr := json.Unmarshal(respBody, &decoded); decErr != nil {
		return emitCLIError("recovery rollback", vault.MeshName, false, jsonOut, "RECOVERY-DECODE",
			fmt.Sprintf("decode rollback response JSON: %v", decErr),
			"Inspect admin server response", stdout, stderr)
	}

	if jsonOut {
		env := buildEnvelope("recovery rollback", vault.MeshName, false, nil, decoded, false)
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode recovery rollback JSON: %v\n", writeErr)
			return exitError
		}
		return exitOK
	}

	_, _ = fmt.Fprintf(stdout, "Rollback succeeded on %s\n", baseURL)
	_, _ = fmt.Fprintf(stdout, "  mesh_name:          %s\n", vault.MeshName)
	_, _ = fmt.Fprintf(stdout, "  vault_sha256:       %s\n", vault.VaultSHA256)
	_, _ = fmt.Fprintf(stdout, "  mesh_config_sha256: %s\n", vault.MeshConfigSHA256)
	return exitOK
}

func resolveSingleOutPath(outFlag, shortOutFlag string) (string, error) {
	a := strings.TrimSpace(outFlag)
	b := strings.TrimSpace(shortOutFlag)
	if a == "" && b == "" {
		return "", errors.New("missing required --out <vault.json> flag")
	}
	if a != "" && b != "" && a != b {
		return "", fmt.Errorf("conflicting output paths provided: %q vs %q", a, b)
	}
	if a != "" {
		return a, nil
	}
	return b, nil
}

func readLimitedFile(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %q: %w", path, err)
	}
	defer func() {
		_ = f.Close()
	}()
	if fi, statErr := f.Stat(); statErr == nil && fi.Size() > maxBytes {
		return nil, fmt.Errorf("file %q exceeds maximum size of %d bytes", path, maxBytes)
	}
	raw, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read %q: %w", path, err)
	}
	if int64(len(raw)) > maxBytes {
		return nil, fmt.Errorf("file %q exceeds maximum size of %d bytes", path, maxBytes)
	}
	return raw, nil
}

func loadArtifactDigestsFile(path string) ([]recovery.ArtifactDigest, error) {
	raw, err := readLimitedFile(path, maxRecoveryArtifactsBytes)
	if err != nil {
		return nil, err
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, errors.New("artifacts file is empty")
	}
	if trimmed[0] == '[' {
		var list []recovery.ArtifactDigest
		dec := json.NewDecoder(bytes.NewReader(trimmed))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&list); err != nil {
			return nil, fmt.Errorf("decode artifact digests array: %w", err)
		}
		return list, nil
	}

	var wrapper struct {
		ArtifactDigests []recovery.ArtifactDigest `json:"artifact_digests"`
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&wrapper); err != nil {
		return nil, fmt.Errorf("decode artifact digests object: %w", err)
	}
	return wrapper.ArtifactDigests, nil
}

func printRecoveryUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh recovery <subcommand> [flags]

Subcommands:
  snapshot   Seal a validated mesh.yaml into an air-gapped SHA-256 Golden Vault JSON
  verify     Verify Golden Vault tamper integrity and optional live mesh.yaml drift
  rollback   Verify Golden Vault locally and apply zero-downtime Admin API rollback

Run 'magic-box-mesh recovery <subcommand> --help' for subcommand flags.
`)
}

func printRecoverySnapshotUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh recovery snapshot --mesh <mesh.yaml> [--node-fragment <frag.yaml> ...] --out <vault.json> [--artifacts <artifacts.json>] [--json]

Flags:
  --mesh, --config, -c <path>   Path to base mesh.yaml configuration
  --node-fragment <path>        Repeatable magic-box-node/v1 fragment YAML to merge
  --out, -o <path>              Output path for sealed Golden Vault JSON
  --artifacts <path>            Optional JSON file of pinned model/image/eval digests
  --json                        Emit universal CLI JSON envelope to stdout
`)
}

func printRecoveryVerifyUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh recovery verify --vault <vault.json> [--mesh <mesh.yaml>] [--node-fragment <frag.yaml> ...] [--json]

Flags:
  --vault <path>                Path to Golden Vault JSON file
  --mesh, --config, -c <path>   Optional live mesh.yaml to compare for configuration drift
  --node-fragment <path>        Optional repeatable node fragment(s) merged with --mesh
  --json                        Emit universal CLI JSON envelope to stdout
`)
}

func printRecoveryRollbackUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh recovery rollback --admin-url <url> [--admin-key-env MAGIC_BOX_ADMIN_API_KEY] --vault <vault.json> [--reason <text>] [--json]

Flags:
  --admin-url <url>             Admin plane base URL (default: http://127.0.0.1:9090)
  --admin-key-env <ENV>         Environment variable holding X-Admin-API-Key (default: MAGIC_BOX_ADMIN_API_KEY)
  --vault <path>                Path to verified Golden Vault JSON file
  --reason <text>               Optional audit reason for rollback event
  --timeout <duration>          HTTP request timeout (default: 15s)
  --json                        Emit universal CLI JSON envelope to stdout
`)
}
