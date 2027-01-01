// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"text/tabwriter"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/doctor"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func runDoctor(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"mesh":              {kind: flagKindValue},
		"config":            {kind: flagKindValue},
		"c":                 {kind: flagKindValue},
		"node-fragment":     {kind: flagKindValue},
		"mock-env":          {kind: flagKindOptionalValue, defaultValue: string(doctor.MockMixed3VendorHealthy)},
		"allow-public-bind": {kind: flagKindBool},
		"probe-timeout":     {kind: flagKindValue},
		"strict":            {kind: flagKindBool},
		"json":              {kind: flagKindBool},
		"h":                 {kind: flagKindBool},
		"help":              {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("doctor", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh doctor --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("doctor", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var meshFlag, configFlag, shortConfigFlag string
	var nodeFragments stringSliceFlag
	var mockEnvFlag string
	var allowPublicBind, strict, jsonOut bool
	var probeTimeout time.Duration

	fs.StringVar(&meshFlag, "mesh", "", "optional path to mesh.yaml")
	fs.StringVar(&configFlag, "config", "", "alias for --mesh")
	fs.StringVar(&shortConfigFlag, "c", "", "short alias for --mesh")
	fs.Var(&nodeFragments, "node-fragment", "repeatable path to magic-box-node/v1 node fragment YAML")
	fs.StringVar(&mockEnvFlag, "mock-env", "", "offline deterministic mock profile (bare --mock-env defaults to mixed_3vendor_healthy)")
	fs.BoolVar(&allowPublicBind, "allow-public-bind", false, "CLI half of public bind double-lock")
	fs.DurationVar(&probeTimeout, "probe-timeout", 3*time.Second, "per-slice HTTP probe timeout")
	fs.BoolVar(&strict, "strict", false, "exit with code 2 if overall doctor status is WARN")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printDoctorUsage(stdout)
			return exitOK
		}
		return emitCLIError("doctor", "", strict, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh doctor --help'", stdout, stderr)
	}

	if probeTimeout <= 0 {
		return emitCLIError("doctor", "", strict, jsonOut, "CLI-FLAGS", fmt.Sprintf("--probe-timeout must be > 0, got %s", probeTimeout), "Pass a positive duration such as --probe-timeout 3s", stdout, stderr)
	}

	mockProfile, mockErr := doctor.NormalizeMockProfile(mockEnvFlag)
	if mockErr != nil {
		return emitCLIError("doctor", "", strict, jsonOut, "DOCTOR-MOCK-PROFILE", mockErr.Error(), "Use one of: tailscale_healthy, tailscale_down, public_bind_violation, zombie_slice_degraded, mixed_3vendor_healthy", stdout, stderr)
	}

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), false)
	if pathErr != nil {
		return emitCLIError("doctor", "", strict, jsonOut, "CLI-ARGS", pathErr.Error(), "Run 'magic-box-mesh doctor --help'", stdout, stderr)
	}

	var cfg *planner.MeshConfig
	if len(nodeFragments) > 0 && meshPath == "" {
		return emitCLIError("doctor", "", strict, jsonOut, "CLI-ARGS", "--node-fragment requires a base --mesh <mesh.yaml> path", "Pass --mesh <mesh.yaml> together with --node-fragment", stdout, stderr)
	}
	if meshPath != "" {
		loaded, loadErr := planner.LoadConfigWithFragments(meshPath, nodeFragments)
		if loadErr != nil {
			return emitCLIError("doctor", "", strict, jsonOut, "MESH-LOAD", loadErr.Error(), "Verify mesh.yaml path, UTF-8 YAML syntax, and magic-box-mesh/v1 schema fields", stdout, stderr)
		}
		cfg = loaded
	}

	report, runErr := doctor.Run(ctx, cfg, doctor.Options{
		MockEnv:         mockProfile,
		AllowPublicFlag: allowPublicBind,
		ProbeTimeout:    probeTimeout,
	})
	if runErr != nil {
		meshName := ""
		if cfg != nil {
			meshName = cfg.Metadata.Name
		}
		return emitCLIError("doctor", meshName, strict, jsonOut, "DOCTOR-RUN", runErr.Error(), "Inspect diagnostic parameters and retry", stdout, stderr)
	}

	diags := diagnosticsFromDoctorChecks(report.Checks)
	forceFail := report.OverallStatus == doctor.StatusFail
	env := buildEnvelope("doctor", report.MeshName, strict, diags, report, forceFail)
	if jsonOut {
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode doctor JSON: %v\n", writeErr)
			return exitError
		}
		return env.ExitCode
	}

	printDoctorText(stdout, report, env)
	return env.ExitCode
}

func printDoctorText(w io.Writer, report *doctor.DoctorReport, env cliEnvelope) {
	profileSuffix := ""
	if report.MockProfile != "" {
		profileSuffix = fmt.Sprintf("  profile=%s", report.MockProfile)
	}
	meshSuffix := ""
	if report.MeshName != "" {
		meshSuffix = fmt.Sprintf("  mesh=%s", report.MeshName)
	}
	_, _ = fmt.Fprintf(w, "DOCTOR %s  mode=%s%s%s\n", env.Status, report.Mode, profileSuffix, meshSuffix)
	_, _ = fmt.Fprintf(w, "Summary: errors=%d warnings=%d infos=%d (strict=%t)\n\n",
		env.Summary.Errors, env.Summary.Warnings, env.Summary.Infos, env.Strict)

	tw := tabwriter.NewWriter(w, 0, 2, 2, ' ', 0)
	_, _ = fmt.Fprintln(tw, "  CHECK_ID\tSTATUS\tNAME\tDETAIL")
	for _, c := range report.Checks {
		_, _ = fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\n", c.CheckID, c.Status, c.Name, c.Detail)
	}
	_ = tw.Flush()

	hasRemediations := false
	for _, c := range report.Checks {
		if c.Status != doctor.StatusPass && c.Remediation != "" {
			if !hasRemediations {
				_, _ = io.WriteString(w, "\nRemediations:\n")
				hasRemediations = true
			}
			_, _ = fmt.Fprintf(w, "  - %s [%s]: %s\n", c.CheckID, c.Status, c.Remediation)
		}
	}
}

func printDoctorUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh doctor [--mesh <mesh.yaml>] [--node-fragment <frag.yaml> ...] [--mock-env [profile]] [--allow-public-bind] [--probe-timeout 3s] [--strict] [--json]
  magic-box-mesh doctor [<mesh.yaml>] [--node-fragment <frag.yaml> ...] [--mock-env [profile]] [--strict] [--json]

Flags:
  --mesh, --config, -c <path>   Optional path to mesh.yaml configuration file
  --node-fragment <path>        Repeatable magic-box-node/v1 fragment YAML to merge into mesh
  --mock-env [profile]          Offline deterministic mock profile (bare flag defaults to mixed_3vendor_healthy)
                                Profiles: tailscale_healthy, tailscale_down, public_bind_violation,
                                          zombie_slice_degraded, mixed_3vendor_healthy
  --allow-public-bind           CLI half of TRAP-08 public-bind double-lock
  --probe-timeout <duration>    Bounded HTTP probe timeout per slice (default: 3s)
  --strict                      Exit with code 2 when overall status is WARN
  --json                        Emit universal CLI JSON envelope to stdout
`)
}
