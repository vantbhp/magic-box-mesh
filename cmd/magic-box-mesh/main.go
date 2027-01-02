// SPDX-License-Identifier: Apache-2.0

// Command magic-box-mesh is the unified Zero-K8s CLI and L7 inference router
// for multi-vendor bare-metal accelerator meshes.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/vantbhp/magic-box-mesh/internal/version"
)

func main() {
	os.Exit(run(context.Background(), os.Args[1:], os.Stdout, os.Stderr))
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printGlobalUsage(stderr)
		return exitError
	}

	subcmd := strings.ToLower(strings.TrimSpace(args[0]))
	subArgs := args[1:]

	switch subcmd {
	case "-h", "--help", "help":
		printGlobalUsage(stdout)
		return exitOK
	case "version", "-v", "--version":
		return runVersion(subArgs, stdout, stderr)
	case "validate":
		return runValidate(subArgs, stdout, stderr)
	case "plan":
		return runPlan(subArgs, stdout, stderr)
	case "emit":
		return runEmit(subArgs, stdout, stderr)
	case "doctor":
		return runDoctor(ctx, subArgs, stdout, stderr)
	case "serve":
		return runServe(ctx, subArgs, stdout, stderr, nil)
	case "top":
		return runTop(ctx, subArgs, os.Stdin, stdout, stderr)
	case "recovery":
		return runRecovery(ctx, subArgs, stdout, stderr)
	case "healthcheck":
		return runHealthcheck(ctx, subArgs, stdout, stderr)
	default:
		msg := fmt.Sprintf("unknown subcommand %q", args[0])
		if hasJSONFlag(subArgs) {
			env := buildEnvelope(
				subcmd,
				"",
				false,
				[]cliDiagnostic{
					errorDiagnostic(
						"CLI-UNKNOWN-CMD",
						"cli",
						msg,
						"Run 'magic-box-mesh --help' to list supported subcommands",
					),
				},
				nil,
				true,
			)
			_ = writeEnvelope(stdout, env)
			return exitError
		}
		_, _ = fmt.Fprintf(stderr, "error: %s\n\n", msg)
		printGlobalUsage(stderr)
		return exitError
	}
}

type versionData struct {
	Version   string `json:"version"`
	Commit    string `json:"commit"`
	BuildDate string `json:"build_date"`
	Full      string `json:"full"`
}

func runVersion(args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"json": {kind: flagKindBool},
		"h":    {kind: flagKindBool},
		"help": {kind: flagKindBool},
	}
	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("version", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh version --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("version", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var jsonOut bool
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printVersionUsage(stdout)
			return exitOK
		}
		return emitCLIError("version", "", false, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh version --help'", stdout, stderr)
	}

	if fs.NArg() > 0 {
		return emitCLIError("version", "", false, jsonOut, "CLI-ARGS", fmt.Sprintf("unexpected positional arguments: %v", fs.Args()), "Run 'magic-box-mesh version [--json]'", stdout, stderr)
	}

	if jsonOut {
		data := versionData{
			Version:   version.Version,
			Commit:    version.Commit,
			BuildDate: version.BuildDate,
			Full:      version.String(),
		}
		env := buildEnvelope("version", "", false, nil, data, false)
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode version JSON: %v\n", writeErr)
			return exitError
		}
		return exitOK
	}

	_, _ = fmt.Fprintln(stdout, version.String())
	return exitOK
}

func printGlobalUsage(w io.Writer) {
	_, _ = io.WriteString(w, `magic-box-mesh: Multi-Vendor Bare-Metal AI Inference Mesh Router (Zero-K8s)

Usage:
  magic-box-mesh <command> [flags] [arguments]

Commands:
  validate     Validate a mesh.yaml topology against MESH-GUARD-01..10 (offline)
  plan         Compute deterministic HBM, pool, and routing plan (offline)
  emit         Emit hardened Docker Compose, SSH, systemd, and Tailscale artifacts
  doctor       Run MESH-DOC-01..08 pre-flight host, network, and slice diagnostics
  serve        Start isolated Data Plane and Admin Plane L7 inference servers
  top          Live zero-dependency TUI monitor and operator console over Admin API
  recovery     Air-gapped Golden Vault snapshot, verify, and zero-downtime rollback
  healthcheck  Run zero-redirect HTTP 200 liveness probe (distroless container safe)
  version      Print build version, commit, and build timestamp

Exit Codes:
  0  PASS / OK
  1  ERROR / FAIL / INFEASIBLE
  2  WARN under --strict

Run 'magic-box-mesh <command> --help' for command-specific flags.
`)
}

func printVersionUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh version [--json]

Flags:
  --json    Emit universal CLI JSON envelope to stdout
`)
}
