// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/doctor"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	cliSchemaVersion = "magic-box-mesh/cli-v1"

	exitOK         = 0
	exitError      = 1
	exitStrictWarn = 2

	statusPass = "PASS"
	statusWarn = "WARN"
	statusFail = "FAIL"
)

type cliSummary struct {
	Errors   int `json:"errors"`
	Warnings int `json:"warnings"`
	Infos    int `json:"infos"`
}

type cliDiagnostic struct {
	Code        string `json:"code"`
	Severity    string `json:"severity"`
	Scope       string `json:"scope,omitempty"`
	Message     string `json:"message"`
	Remediation string `json:"remediation,omitempty"`
}

type cliEnvelope struct {
	SchemaVersion string          `json:"schema_version"`
	Command       string          `json:"command"`
	MeshName      string          `json:"mesh_name"`
	Status        string          `json:"status"`
	ExitCode      int             `json:"exit_code"`
	Strict        bool            `json:"strict"`
	TimestampUTC  string          `json:"timestamp_utc"`
	Summary       cliSummary      `json:"summary"`
	Diagnostics   []cliDiagnostic `json:"diagnostics"`
	Data          any             `json:"data,omitempty"`
}

func errorDiagnostic(code, scope, message, remediation string) cliDiagnostic {
	return cliDiagnostic{
		Code:        code,
		Severity:    string(planner.SeverityError),
		Scope:       scope,
		Message:     message,
		Remediation: remediation,
	}
}

func diagnosticsFromViolations(violations []planner.GuardViolation) []cliDiagnostic {
	out := make([]cliDiagnostic, 0, len(violations))
	for _, v := range violations {
		out = append(out, cliDiagnostic{
			Code:        v.Code,
			Severity:    string(v.Severity),
			Scope:       v.Scope,
			Message:     v.Message,
			Remediation: v.Remediation,
		})
	}
	return out
}

func diagnosticsFromDoctorChecks(checks []doctor.DoctorCheck) []cliDiagnostic {
	out := make([]cliDiagnostic, 0, len(checks))
	for _, c := range checks {
		switch c.Status {
		case doctor.StatusFail:
			out = append(out, cliDiagnostic{
				Code:        c.CheckID,
				Severity:    string(planner.SeverityError),
				Scope:       c.Name,
				Message:     c.Detail,
				Remediation: c.Remediation,
			})
		case doctor.StatusWarn:
			out = append(out, cliDiagnostic{
				Code:        c.CheckID,
				Severity:    string(planner.SeverityWarn),
				Scope:       c.Name,
				Message:     c.Detail,
				Remediation: c.Remediation,
			})
		}
	}
	return out
}

func buildEnvelope(
	command string,
	meshName string,
	strict bool,
	diags []cliDiagnostic,
	data any,
	forceFail bool,
) cliEnvelope {
	if diags == nil {
		diags = []cliDiagnostic{}
	}

	var summary cliSummary
	for _, d := range diags {
		switch d.Severity {
		case string(planner.SeverityError):
			summary.Errors++
		case string(planner.SeverityWarn):
			summary.Warnings++
		default:
			summary.Infos++
		}
	}

	status := statusPass
	code := exitOK
	switch {
	case summary.Errors > 0 || forceFail:
		status = statusFail
		code = exitError
	case summary.Warnings > 0:
		status = statusWarn
		if strict {
			code = exitStrictWarn
		}
	}

	return cliEnvelope{
		SchemaVersion: cliSchemaVersion,
		Command:       command,
		MeshName:      meshName,
		Status:        status,
		ExitCode:      code,
		Strict:        strict,
		TimestampUTC:  time.Now().UTC().Format(time.RFC3339),
		Summary:       summary,
		Diagnostics:   diags,
		Data:          data,
	}
}

func writeEnvelope(w io.Writer, env cliEnvelope) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	return enc.Encode(env)
}

func emitCLIError(
	command string,
	meshName string,
	strict bool,
	jsonOut bool,
	code string,
	message string,
	remediation string,
	stdout io.Writer,
	stderr io.Writer,
) int {
	if jsonOut {
		env := buildEnvelope(
			command,
			meshName,
			strict,
			[]cliDiagnostic{errorDiagnostic(code, command, message, remediation)},
			nil,
			true,
		)
		if err := writeEnvelope(stdout, env); err != nil {
			_, _ = fmt.Fprintf(stderr, "error: encode JSON envelope: %v\n", err)
		}
		return exitError
	}

	_, _ = fmt.Fprintf(stderr, "error [%s]: %s\n", code, message)
	if remediation != "" {
		_, _ = fmt.Fprintf(stderr, "remediation: %s\n", remediation)
	}
	return exitError
}
