// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"fmt"
	"io"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func runPlan(args []string, stdout, stderr io.Writer) int {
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
		return emitCLIError("plan", "", false, wantJSON, "CLI-FLAGS", err.Error(), "Run 'magic-box-mesh plan --help'", stdout, stderr)
	}

	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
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
			printPlanUsage(stdout)
			return exitOK
		}
		return emitCLIError("plan", "", strict, wantJSON, "CLI-FLAGS", parseErr.Error(), "Run 'magic-box-mesh plan --help'", stdout, stderr)
	}

	meshPath, pathErr := resolveMeshPath(meshFlag, configFlag, shortConfigFlag, fs.Args(), true)
	if pathErr != nil {
		return emitCLIError("plan", "", strict, jsonOut, "CLI-ARGS", pathErr.Error(), "Run 'magic-box-mesh plan --help'", stdout, stderr)
	}

	cfg, loadErr := planner.LoadConfigWithFragments(meshPath, nodeFragments)
	if loadErr != nil {
		return emitCLIError("plan", "", strict, jsonOut, "MESH-LOAD", loadErr.Error(), "Verify mesh.yaml path, UTF-8 YAML syntax, and magic-box-mesh/v1 schema fields", stdout, stderr)
	}

	report, planErr := planner.Plan(cfg)
	if planErr != nil {
		return emitCLIError("plan", cfg.Metadata.Name, strict, jsonOut, "MESH-PLAN", planErr.Error(), "Verify mesh topology configuration", stdout, stderr)
	}

	diags := diagnosticsFromViolations(report.Violations)
	env := buildEnvelope("plan", report.MeshName, strict, diags, report, !report.Feasible)
	if jsonOut {
		if writeErr := writeEnvelope(stdout, env); writeErr != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode plan JSON: %v\n", writeErr)
			return exitError
		}
		return env.ExitCode
	}

	printPlanText(stdout, report, env)
	return env.ExitCode
}

func printPlanText(w io.Writer, report *planner.PlanReport, env cliEnvelope) {
	_, _ = fmt.Fprintf(w, "PLAN %s  mesh=%s  cluster=%s  feasible=%t\n",
		env.Status, report.MeshName, report.ClusterID, report.Feasible)
	_, _ = fmt.Fprintf(w, "Totals: nodes=%d fabrics=%d pools=%d slices=%d models=%d HBM=%.2f/%.2f GiB\n",
		report.NodeCount, report.FabricDomainCount, report.PoolCount, report.SliceCount,
		report.ModelCount, report.AllocatedHBMGiB, report.TotalHBMGiB)

	if len(report.Nodes) > 0 {
		_, _ = io.WriteString(w, "\nNodes:\n")
		tw := tabwriter.NewWriter(w, 0, 2, 2, ' ', 0)
		_, _ = fmt.Fprintln(tw, "  NODE_ID\tVENDOR\tSKU\tARCH\tFABRIC\tSLICES\tALLOC_HBM\tTOTAL_HBM\tUTIL%\tCOST_TIER")
		for _, n := range report.Nodes {
			_, _ = fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\t%s\t%d\t%.2f GiB\t%.2f GiB\t%.1f%%\t%s\n",
				n.NodeID, n.Vendor, n.SKU, n.Arch, n.FabricDomainID,
				n.SliceCount, n.AllocatedHBMGiB, n.TotalHBMGiB, n.UtilizationPct, n.CostTier)
		}
		_ = tw.Flush()
	}

	if len(report.ModelRoutes) > 0 {
		_, _ = io.WriteString(w, "\nModel Routes:\n")
		tw := tabwriter.NewWriter(w, 0, 2, 2, ' ', 0)
		_, _ = fmt.Fprintln(tw, "  MODEL_ID\tSLA\tVENDORS\tPOOLS\tSLICES\tCANARY")
		for _, m := range report.ModelRoutes {
			vendors := make([]string, len(m.Vendors))
			for i, v := range m.Vendors {
				vendors[i] = string(v)
			}
			_, _ = fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\t%d\t%t\n",
				m.ModelID, m.DefaultSLATier, strings.Join(vendors, ","),
				strings.Join(m.OrderedPoolIDs, ","), m.SliceCount, m.HasCanary)
		}
		_ = tw.Flush()
	}

	if len(report.Invariants) > 0 {
		_, _ = io.WriteString(w, "\nInvariants:\n")
		keys := make([]string, 0, len(report.Invariants))
		for k := range report.Invariants {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		tw := tabwriter.NewWriter(w, 0, 2, 2, ' ', 0)
		for _, k := range keys {
			_, _ = fmt.Fprintf(tw, "  %s\t%s\n", k, report.Invariants[k])
		}
		_ = tw.Flush()
	}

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

func printPlanUsage(w io.Writer) {
	_, _ = io.WriteString(w, `Usage:
  magic-box-mesh plan [--mesh <mesh.yaml>] [--node-fragment <frag.yaml> ...] [--strict] [--json]
  magic-box-mesh plan <mesh.yaml> [--node-fragment <frag.yaml> ...] [--strict] [--json]

Flags:
  --mesh, --config, -c <path>   Path to mesh.yaml configuration file
  --node-fragment <path>        Repeatable magic-box-node/v1 fragment YAML to merge into mesh
  --strict                      Exit with code 2 when warnings are present
  --json                        Emit universal CLI JSON envelope (data embeds PlanReport)
`)
}
