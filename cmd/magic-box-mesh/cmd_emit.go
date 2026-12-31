// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"

	"github.com/vantbhp/magic-box-mesh/internal/emitter"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func runEmit(args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"mesh":    {kind: flagKindValue},
		"config":  {kind: flagKindValue},
		"c":       {kind: flagKindValue},
		"out-dir": {kind: flagKindValue},
		"out":     {kind: flagKindValue},
		"o":       {kind: flagKindValue},
		"format":  {kind: flagKindValue},
		"image":   {kind: flagKindValue},
		"strict":  {kind: flagKindBool},
		"json":    {kind: flagKindBool},
		"h":       {kind: flagKindBool},
		"help":    {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("emit", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh emit --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("emit", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var meshFlag, configFlag, shortConfigFlag string
	var outDirFlag, outFlag, shortOutFlag string
	var formatFlag, imageFlag string
	var strict, jsonOut bool
	fs.StringVar(&meshFlag, "mesh", "", "path to mesh.yaml")
	fs.StringVar(&configFlag, "config", "", "alias for --mesh")
	fs.StringVar(&shortConfigFlag, "c", "", "short alias for --mesh")
	fs.StringVar(&outDirFlag, "out-dir", "", "output directory for generated deployment artifacts")
	fs.StringVar(&outFlag, "out", "", "alias for --out-dir")
	fs.StringVar(&shortOutFlag, "o", "", "short alias for --out-dir")
	fs.StringVar(&formatFlag, "format", string(emitter.FormatAll), "artifact format: all|compose|ssh|tailscale")
	fs.StringVar(&imageFlag, "image", "", "override container image reference")
	fs.BoolVar(&strict, "strict", false, "refuse emitting with exit code 2 if warnings are present")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printEmitUsage(stdout)
			return exitOK
		}
		return emitCLIError("emit", "", strict, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh emit --help'", stdout, stderr)
	}

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), true)
	if pathErr != nil {
		return emitCLIError("emit", "", strict, jsonOut, "CLI-ARGS", pathErr.Error(), "Run 'magic-box-mesh emit --help'", stdout, stderr)
	}

	outDir, outErr := resolveOutDir(outDirFlag, outFlag, shortOutFlag)
	if outErr != nil {
		return emitCLIError("emit", "", strict, jsonOut, "CLI-ARGS", outErr.Error(), "Run 'magic-box-mesh emit --help'", stdout, stderr)
	}

	emitFormat, fmtErr := parseEmitFormat(formatFlag)
	if fmtErr != nil {
		return emitCLIError("emit", "", strict, jsonOut, "CLI-FLAGS", fmtErr.Error(), "Use --format all|compose|ssh|tailscale", stdout, stderr)
	}

	cfg, loadErr := planner.LoadConfig(meshPath)
	if loadErr != nil {
		return emitCLIError("emit", "", strict, jsonOut, "MESH-LOAD", loadErr.Error(), "Verify mesh.yaml path, UTF-8 YAML syntax, and magic-box-mesh/v1 schema fields", stdout, stderr)
	}

	report, planErr := planner.Plan(cfg)
	if planErr != nil {
		return emitCLIError("emit", cfg.Metadata.Name, strict, jsonOut, "MESH-PLAN", planErr.Error(), "Verify mesh topology configuration", stdout, stderr)
	}

	diags := diagnosticsFromViolations(report.Violations)
	if !report.Feasible {
		env := buildEnvelope("emit", report.MeshName, strict, diags, report, true)
		if jsonOut {
			if writeErr := writeEnvelope(stdout, env); writeErr != nil {
				_, _ = fmt.Fprintf(stderr, "error: encode emit JSON: %v\n", writeErr)
			}
			return exitError
		}
		_, _ = fmt.Fprintf(stderr, "error [MESH-INFEASIBLE]: refusing to emit artifacts for infeasible plan %q (%d error(s))\n",
			report.MeshName, env.Summary.Errors)
		for _, d := range env.Diagnostics {
			if d.Severity == string(planner.SeverityError) {
				_, _ = fmt.Fprintf(stderr, "  [%s] %s (%s): %s\n", d.Severity, d.Code, d.Scope, d.Message)
			}
		}
		return exitError
	}

	if strict && report.HasWarnings {
		env := buildEnvelope("emit", report.MeshName, strict, diags, report, false)
		if jsonOut {
			if writeErr := writeEnvelope(stdout, env); writeErr != nil {
				_, _ = fmt.Fprintf(stderr, "error: encode emit JSON: %v\n", writeErr)
				return exitError
			}
			return env.ExitCode
		}
		_, _ = fmt.Fprintf(stderr, "error [MESH-STRICT-WARN]: refusing to emit artifacts under --strict with %d warning(s)\n", env.Summary.Warnings)
		for _, d := range env.Diagnostics {
			if d.Severity == string(planner.SeverityWarn) {
				_, _ = fmt.Fprintf(stderr, "  [%s] %s (%s): %s\n", d.Severity, d.Code, d.Scope, d.Message)
			}
		}
		return exitStrictWarn
	}

	res, emitErr := emitter.Emit(cfg, report, emitter.EmitOptions{
		OutDir:   outDir,
		Format:   emitFormat,
		ImageRef: strings.TrimSpace(imageFlag),
	})
	if emitErr != nil {
		return emitCLIError("emit", cfg.Metadata.Name, strict, jsonOut, "MESH-EMIT", emitErr.Error(), "Check bind addresses, SSH settings, and output directory permissions", stdout, stderr)
	}

	env := buildEnvelope("emit", res.MeshName, strict, diags, res, false)
	if jsonOut {
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode emit JSON: %v\n", writeErr)
			return exitError
		}
		return env.ExitCode
	}

	printEmitText(stdout, res, env)
	return env.ExitCode
}

func parseEmitFormat(raw string) (emitter.EmitFormat, error) {
	switch emitter.EmitFormat(strings.ToLower(strings.TrimSpace(raw))) {
	case "", emitter.FormatAll:
		return emitter.FormatAll, nil
	case emitter.FormatCompose:
		return emitter.FormatCompose, nil
	case emitter.FormatSSH:
		return emitter.FormatSSH, nil
	case emitter.FormatTailscale:
		return emitter.FormatTailscale, nil
	default:
		return "", fmt.Errorf("unsupported --format %q (expected all, compose, ssh, or tailscale)", raw)
	}
}

func printEmitText(w io.Writer, res *emitter.EmitResult, env cliEnvelope) {
	_, _ = fmt.Fprintf(w, "EMIT %s  mesh=%s  format=%s  out_dir=%s  files=%d\n",
		env.Status, res.MeshName, res.Format, res.OutDir, len(res.Files))
	if len(res.Files) > 0 {
		_, _ = io.WriteString(w, "\nArtifacts:\n")
		tw := tabwriter.NewWriter(w, 0, 2, 2, ' ', 0)
		_, _ = fmt.Fprintln(tw, "  PATH\tKIND\tMODE\tBYTES\tSHA256")
		for _, f := range res.Files {
			shortHash := f.SHA256
			if len(shortHash) > 16 {
				shortHash = shortHash[:16]
			}
			_, _ = fmt.Fprintf(tw, "  %s\t%s\t%04o\t%d\t%s\n",
				f.Path, f.Kind, f.Mode, f.Bytes, shortHash)
		}
		_ = tw.Flush()
	}
}

func printEmitUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh emit [--mesh <mesh.yaml>] --out-dir <dir> [--format all|compose|ssh|tailscale] [--image <ref>] [--strict] [--json]
  magic-box-mesh emit <mesh.yaml> -o <dir> [--format all|compose|ssh|tailscale] [--json]

Flags:
  --mesh, --config, -c <path>   Path to mesh.yaml configuration file
  --out-dir, --out, -o <dir>    Target output directory for generated artifacts
  --format <kind>               Artifact group: all, compose, ssh, tailscale (default: all)
  --image <ref>                 Override container image reference
  --strict                      Refuse emitting with exit code 2 when warnings are present
  --json                        Emit universal CLI JSON envelope to stdout
`)
}
