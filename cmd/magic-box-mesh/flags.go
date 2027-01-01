// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"flag"
	"fmt"
	"strings"
)

type flagKind uint8

const (
	flagKindBool flagKind = iota
	flagKindValue
	flagKindOptionalValue
)

type flagSpec struct {
	kind         flagKind
	defaultValue string
}

// normalizeArgs reorders flags and positional arguments so Go's stdlib flag.FlagSet
// accepts flags both before and after positional arguments (e.g. "plan mesh.yaml --strict --json").
// For optional-value flags such as "--mock-env", if the next token is absent or begins with "-",
// the flag is rewritten to "--<name>=<defaultValue>" so it never swallows subsequent flags.
func normalizeArgs(args []string, specs map[string]flagSpec) ([]string, error) {
	var flagsOut []string
	var posOut []string

	for i := 0; i < len(args); i++ {
		tok := args[i]

		if tok == "--" {
			posOut = append(posOut, args[i+1:]...)
			break
		}

		// Single "-" or non-flag token is a positional argument.
		if !strings.HasPrefix(tok, "-") || tok == "-" {
			posOut = append(posOut, tok)
			continue
		}

		rawBody := strings.TrimLeft(tok, "-")
		if rawBody == "" {
			posOut = append(posOut, tok)
			continue
		}

		name := rawBody
		hasEq := false
		if eqIdx := strings.IndexByte(rawBody, '='); eqIdx >= 0 {
			name = rawBody[:eqIdx]
			hasEq = true
		}

		spec, known := specs[name]
		if !known {
			// Preserve unknown flags in the flag section so flag.FlagSet reports a clear error.
			flagsOut = append(flagsOut, tok)
			continue
		}

		switch spec.kind {
		case flagKindBool:
			flagsOut = append(flagsOut, tok)

		case flagKindValue:
			if hasEq {
				flagsOut = append(flagsOut, tok)
				continue
			}
			if i+1 >= len(args) {
				return nil, fmt.Errorf("flag %q requires a value", tok)
			}
			flagsOut = append(flagsOut, tok, args[i+1])
			i++

		case flagKindOptionalValue:
			if hasEq {
				flagsOut = append(flagsOut, tok)
				continue
			}
			// Safe lookahead: if next token is absent, "--", or starts with "-",
			// bind the default value without consuming the following flag.
			if i+1 >= len(args) || args[i+1] == "--" || (strings.HasPrefix(args[i+1], "-") && args[i+1] != "-") {
				flagsOut = append(flagsOut, fmt.Sprintf("--%s=%s", name, spec.defaultValue))
				continue
			}
			flagsOut = append(flagsOut, tok, args[i+1])
			i++
		}
	}

	out := make([]string, 0, len(flagsOut)+len(posOut))
	out = append(out, flagsOut...)
	out = append(out, posOut...)
	return out, nil
}

// hasJSONFlag scans args (before "--") to detect whether the caller requested JSON output.
func hasJSONFlag(args []string) bool {
	for _, tok := range args {
		if tok == "--" {
			return false
		}
		if tok == "--json" || tok == "-json" || tok == "--json=true" || tok == "-json=true" {
			return true
		}
		if tok == "--json=false" || tok == "-json=false" {
			return false
		}
	}
	return false
}

// isHelpErr reports whether err is flag.ErrHelp.
func isHelpErr(err error) bool {
	return errors.Is(err, flag.ErrHelp)
}

// stringSliceFlag collects repeatable flag values (e.g. --node-fragment).
type stringSliceFlag []string

func (s *stringSliceFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *stringSliceFlag) Set(v string) error {
	trimmed := strings.TrimSpace(v)
	if trimmed == "" {
		return errors.New("flag value must not be empty")
	}
	*s = append(*s, trimmed)
	return nil
}

// resolveMeshPath reconciles --mesh, --config, -c, and an optional single positional argument.
func resolveMeshPath(meshFlag, configFlag, shortConfigFlag string, positionals []string, required bool) (string, error) {
	if len(positionals) > 1 {
		return "", fmt.Errorf("expected at most 1 positional mesh config path, got %d (%v)", len(positionals), positionals)
	}

	candidates := make([]string, 0, 4)
	addCandidate := func(raw string) {
		trimmed := strings.TrimSpace(raw)
		if trimmed != "" {
			candidates = append(candidates, trimmed)
		}
	}
	addCandidate(meshFlag)
	addCandidate(configFlag)
	addCandidate(shortConfigFlag)
	if len(positionals) == 1 {
		addCandidate(positionals[0])
	}

	if len(candidates) == 0 {
		if required {
			return "", errors.New("missing mesh config path: pass --mesh <mesh.yaml>, --config <mesh.yaml>, -c <mesh.yaml>, or a positional <mesh.yaml>")
		}
		return "", nil
	}

	chosen := candidates[0]
	for _, other := range candidates[1:] {
		if other != chosen {
			return "", fmt.Errorf("conflicting mesh config paths provided: %q vs %q", chosen, other)
		}
	}
	return chosen, nil
}

// resolveOutDir reconciles --out-dir, --out, and -o flags for emit.
func resolveOutDir(outDirFlag, outFlag, shortOutFlag string) (string, error) {
	candidates := make([]string, 0, 3)
	for _, raw := range []string{outDirFlag, outFlag, shortOutFlag} {
		if trimmed := strings.TrimSpace(raw); trimmed != "" {
			candidates = append(candidates, trimmed)
		}
	}
	if len(candidates) == 0 {
		return "", errors.New("missing output directory: pass --out-dir <dir>, --out <dir>, or -o <dir>")
	}
	chosen := candidates[0]
	for _, other := range candidates[1:] {
		if other != chosen {
			return "", fmt.Errorf("conflicting output directories provided: %q vs %q", chosen, other)
		}
	}
	return chosen, nil
}
