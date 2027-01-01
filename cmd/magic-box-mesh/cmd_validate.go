// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"fmt"
	"io"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

type validateData struct {
	MeshName          string                   `json:"mesh_name"`
	ClusterID         string                   `json:"cluster_id"`
	Valid             bool                     `json:"valid"`
	NodeCount         int                      `json:"node_count"`
	FabricDomainCount int                      `json:"fabric_domain_count"`
	PoolCount         int                      `json:"pool_count"`
	SliceCount        int                      `json:"slice_count"`
	ModelCount        int                      `json:"model_count"`
	Violations        []planner.GuardViolation `json:"violations"`
}

func runValidate(args []string, stdout, stderr io.Writer) int {
	specs := map[string]flagSpec{
		"mesh":          {kind: flagKindValue},
		"config":        {kind: flagKindValue},
		"c":             {kind: flagKindValue},
		"node-fragment": {kind: flagKindValue},
		"strict":        {kind: flagKindBool},
		"json":          {kind: flagKindBool},
		"h":             {kind: flagKindBool},
		"help":          {kind: flagKindBool},
	}

	wantJSON := hasJSONFlag(args)
	norm, err := normalizeArgs(args, specs)
	if err != nil {
		return emitCLIError("validate", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh validate --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var meshFlag, configFlag, shortConfigFlag string
	var nodeFragments stringSliceFlag
	var strict, jsonOut bool
	fs.StringVar(&meshFlag, "mesh", "", "path to mesh.yaml")
	fs.StringVar(&configFlag, "config", "", "alias for --mesh")
	fs.StringVar(&shortConfigFlag, "c", "", "short alias for --mesh")
	fs.Var(&nodeFragments, "node-fragment", "repeatable path to magic-box-node/v1 node fragment YAML")
	fs.BoolVar(&strict, "strict", false, "exit with code 2 if any WARN diagnostic is present")
	fs.BoolVar(&jsonOut, "json", false, "emit machine-readable JSON envelope")

	if parseErr := fs.Parse(norm); parseErr != nil {
		if isHelpErr(parseErr) {
			printValidateUsage(stdout)
			return exitOK
		}
		return emitCLIError("validate", "", strict, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh validate --help'", stdout, stderr)
	}

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), true)
	if pathErr != nil {
		return emitCLIError("validate", "", strict, jsonOut, "CLI-ARGS", pathErr.Error(), "Run 'magic-box-mesh validate --help'", stdout, stderr)
	}

	cfg, loadErr := planner.LoadConfigWithFragments(meshPath, nodeFragments)
	if loadErr != nil {
		return emitCLIError("validate", "", strict, jsonOut, "MESH-LOAD", loadErr.Error(), "Verify mesh.yaml path, UTF-8 YAML syntax, and magic-box-mesh/v1 schema fields", stdout, stderr)
	}

	violations := planner.Validate(cfg)
	if violations == nil {
		violations = []planner.GuardViolation{}
	}
	diags := diagnosticsFromViolations(violations)

	sliceCount := 0
	for _, p := range cfg.Pools {
		sliceCount += len(p.Slices)
	}
	errCount := 0
	for _, v := range violations {
		if v.Severity == planner.SeverityError {
			errCount++
		}
	}

	data := validateData{
		MeshName:          cfg.Metadata.Name,
		ClusterID:         cfg.Metadata.ClusterID,
		Valid:             errCount == 0,
		NodeCount:         len(cfg.Nodes),
		FabricDomainCount: len(cfg.FabricDomains),
		PoolCount:         len(cfg.Pools),
		SliceCount:        sliceCount,
		ModelCount:        len(cfg.Models),
		Violations:        violations,
	}

	env := buildEnvelope("validate", cfg.Metadata.Name, strict, diags, data, !data.Valid)
	if jsonOut {
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode validate JSON: %v\n", writeErr)
			return exitError
		}
		return env.ExitCode
	}

	printValidateText(stdout, data, env)
	return env.ExitCode
}

func printValidateText(w io.Writer, data validateData, env cliEnvelope) {
	_, _ = fmt.Fprintf(w, "VALIDATE %s  mesh=%s  cluster=%s\n", env.Status, data.MeshName, data.ClusterID)
	_, _ = fmt.Fprintf(w, "Topology: nodes=%d fabrics=%d pools=%d slices=%d models=%d\n",
		data.NodeCount, data.FabricDomainCount, data.PoolCount, data.SliceCount, data.ModelCount)
	_, _ = fmt.Fprintf(w, "Summary:  errors=%d warnings=%d infos=%d (strict=%t)\n",
		env.Summary.Errors, env.Summary.Warnings, env.Summary.Infos, env.Strict)

	if len(env.Diagnostics) > 0 {
		_, _ = io.WriteString(w, "\nDiagnostics:\n")
		for _, d := range env.Diagnostics {
			_, _ = fmt.Fprintf(w, "  [%s] %s (%s): %s\n", d.Severity, d.Code, d.Scope, d.Message)
			if d.Remediation != "" {
				_, _ = fmt.Fprintf(w, "         remediation: %s\n", d.Remediation)
			}
		}
	}
}

func printValidateUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh validate [--mesh <mesh.yaml>] [--node-fragment <frag.yaml> ...] [--strict] [--json]
  magic-box-mesh validate <mesh.yaml> [--node-fragment <frag.yaml> ...] [--strict] [--json]

Flags:
  --mesh, --config, -c <path>   Path to mesh.yaml configuration file
  --node-fragment <path>        Repeatable magic-box-node/v1 fragment YAML to merge into mesh
  --strict                      Exit with code 2 when warnings are present
  --json                        Emit universal CLI JSON envelope to stdout
`)
}
