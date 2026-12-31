// SPDX-License-Identifier: Apache-2.0

package emitter

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
	"github.com/vantbhp/magic-box-mesh/internal/version"
)

const (
	spdxHeaderLine = "# SPDX-License-Identifier: Apache-2.0"
	manifestSchema = "magic-box-mesh/emit-manifest-v1"
)

var (
	envVarNameRE = regexp.MustCompile(`^[A-Z_][A-Z0-9_]{1,63}$`)
	imageRefRE   = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._:/@-]{0,255}$`)
)

// Emit refuses infeasible plans or invalid/secret-bearing configs and writes deterministic
// Apache-2.0 Zero-K8s deployment artifacts plus emit_manifest.json.
func Emit(cfg *planner.MeshConfig, plan *planner.PlanReport, opts EmitOptions) (*EmitResult, error) {
	if cfg == nil {
		return nil, errors.New("emitter: nil MeshConfig")
	}
	if plan == nil {
		return nil, errors.New("emitter: nil PlanReport")
	}
	if !plan.Feasible {
		return nil, fmt.Errorf("emitter: refusing to emit artifacts for infeasible plan %q", plan.MeshName)
	}

	// Re-validate cfg directly as a mandatory safety gate (catches forged plans,
	// secret leaks in MESH-GUARD-09, and unsafe public/wildcard binds in MESH-GUARD-10).
	violations := planner.Validate(cfg)
	var errMsgs []string
	for _, v := range violations {
		if v.Severity == planner.SeverityError {
			errMsgs = append(errMsgs, fmt.Sprintf("%s [%s]: %s", v.Code, v.Scope, v.Message))
		}
	}
	if len(errMsgs) > 0 {
		return nil, fmt.Errorf("emitter: refusing to emit artifacts due to %d validation error(s): %s",
			len(errMsgs), strings.Join(errMsgs, "; "))
	}

	outDir := strings.TrimSpace(opts.OutDir)
	if outDir == "" {
		return nil, errors.New("emitter: out_dir must not be empty")
	}
	cleanOutDir := filepath.Clean(outDir)

	format := opts.Format
	if format == "" {
		format = FormatAll
	}
	switch format {
	case FormatAll, FormatCompose, FormatSSH, FormatTailscale:
	default:
		return nil, fmt.Errorf("emitter: unsupported format %q (expected all, compose, ssh, or tailscale)", format)
	}

	imageRef := strings.TrimSpace(opts.ImageRef)
	if imageRef == "" {
		imageRef = fmt.Sprintf("ghcr.io/vantbhp/magic-box-mesh:%s", defaultImageTag())
	}
	if !imageRefRE.MatchString(imageRef) {
		return nil, fmt.Errorf("emitter: invalid container image reference %q", imageRef)
	}

	// Generate all requested artifacts completely in memory before touching disk.
	var artifacts []plannedArtifact
	if format == FormatAll || format == FormatCompose {
		composeFiles, err := buildComposeArtifacts(cfg, imageRef)
		if err != nil {
			return nil, err
		}
		artifacts = append(artifacts, composeFiles...)
	}
	if format == FormatAll || format == FormatSSH {
		sshFiles, err := buildSSHArtifacts(cfg, plan, imageRef)
		if err != nil {
			return nil, err
		}
		artifacts = append(artifacts, sshFiles...)
	}
	if format == FormatAll || format == FormatTailscale {
		tsFiles, err := buildTailscaleArtifacts(cfg)
		if err != nil {
			return nil, err
		}
		artifacts = append(artifacts, tsFiles...)
	}

	sort.Slice(artifacts, func(i, j int) bool {
		return artifacts[i].RelPath < artifacts[j].RelPath
	})

	// Defense-in-depth verification of relative paths, uniqueness, and SPDX headers.
	seen := make(map[string]struct{}, len(artifacts))
	manifestFiles := make([]EmittedFile, 0, len(artifacts))
	for _, a := range artifacts {
		if err := validateRelPath(a.RelPath); err != nil {
			return nil, err
		}
		if _, dup := seen[a.RelPath]; dup {
			return nil, fmt.Errorf("emitter: duplicate artifact path %q", a.RelPath)
		}
		seen[a.RelPath] = struct{}{}

		if requiresSPDXComment(a.RelPath) && !bytes.Contains(a.Content, []byte(spdxHeaderLine)) {
			return nil, fmt.Errorf("emitter: internal invariant failed: %q missing SPDX Apache-2.0 header", a.RelPath)
		}

		manifestFiles = append(manifestFiles, EmittedFile{
			Path:   a.RelPath,
			Kind:   a.Kind,
			Mode:   uint32(a.Mode.Perm()),
			Bytes:  len(a.Content),
			SHA256: sha256Hex(a.Content),
		})
	}

	manifest := emitManifest{
		SchemaVersion: manifestSchema,
		SPDXLicense:   "Apache-2.0",
		Generator:     "magic-box-mesh/" + defaultImageTag(),
		MeshName:      cfg.Metadata.Name,
		ClusterID:     cfg.Metadata.ClusterID,
		Format:        format,
		Files:         manifestFiles,
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("emitter: marshal emit_manifest.json: %w", err)
	}
	manifestBytes = append(manifestBytes, '\n')

	allArtifacts := make([]plannedArtifact, 0, len(artifacts)+1)
	allArtifacts = append(allArtifacts, artifacts...)
	allArtifacts = append(allArtifacts, plannedArtifact{
		RelPath: "emit_manifest.json",
		Kind:    "manifest",
		Mode:    0o644,
		Content: manifestBytes,
	})
	sort.Slice(allArtifacts, func(i, j int) bool {
		return allArtifacts[i].RelPath < allArtifacts[j].RelPath
	})

	if err := os.MkdirAll(cleanOutDir, 0o755); err != nil {
		return nil, fmt.Errorf("emitter: create output directory %q: %w", cleanOutDir, err)
	}

	resultFiles := make([]EmittedFile, 0, len(allArtifacts))
	for _, a := range allArtifacts {
		fullPath := filepath.Join(cleanOutDir, a.RelPath)
		if err := os.WriteFile(fullPath, a.Content, a.Mode.Perm()); err != nil {
			return nil, fmt.Errorf("emitter: write %q: %w", fullPath, err)
		}
		if err := os.Chmod(fullPath, a.Mode.Perm()); err != nil {
			return nil, fmt.Errorf("emitter: chmod %q to %04o: %w", fullPath, a.Mode.Perm(), err)
		}
		resultFiles = append(resultFiles, EmittedFile{
			Path:   a.RelPath,
			Kind:   a.Kind,
			Mode:   uint32(a.Mode.Perm()),
			Bytes:  len(a.Content),
			SHA256: sha256Hex(a.Content),
		})
	}

	return &EmitResult{
		MeshName: cfg.Metadata.Name,
		OutDir:   cleanOutDir,
		Format:   format,
		Files:    resultFiles,
	}, nil
}

func defaultImageTag() string {
	tag := strings.TrimSpace(version.Version)
	if tag == "" {
		return "v0.1.0-gate1"
	}
	return tag
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func validateRelPath(p string) error {
	if p == "" || filepath.IsAbs(p) || strings.Contains(p, "..") || strings.ContainsRune(p, '\\') {
		return fmt.Errorf("emitter: invalid relative artifact path %q", p)
	}
	return nil
}

func requiresSPDXComment(relPath string) bool {
	return strings.HasSuffix(relPath, ".yml") ||
		strings.HasSuffix(relPath, ".yaml") ||
		strings.HasSuffix(relPath, ".sh") ||
		strings.HasSuffix(relPath, ".env.example") ||
		strings.HasSuffix(relPath, ".env.mesh.example") ||
		strings.HasSuffix(relPath, ".service")
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func sanitizeSlug(s string) string {
	lower := strings.ToLower(strings.TrimSpace(s))
	var b strings.Builder
	for _, r := range lower {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-._")
	if out == "" {
		return "mesh"
	}
	return out
}

func dedupeSortedStrings(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	cp := make([]string, len(in))
	copy(cp, in)
	sort.Strings(cp)
	out := cp[:0]
	for _, s := range cp {
		if len(out) == 0 || out[len(out)-1] != s {
			out = append(out, s)
		}
	}
	return out
}
