// SPDX-License-Identifier: Apache-2.0

// Package emitter generates deterministic, Apache-2.0, Zero-K8s bare-metal deployment
// artifacts (Docker Compose, SSH bootstrap and verification scripts, systemd unit,
// Tailscale least-privilege ACLs, and SHA-256 manifest) from validated MeshConfig plans.
package emitter

import "os"

// EmitFormat selects which deployment artifact groups to generate.
type EmitFormat string

const (
	FormatAll       EmitFormat = "all"
	FormatCompose   EmitFormat = "compose"
	FormatSSH       EmitFormat = "ssh"
	FormatTailscale EmitFormat = "tailscale"
)

// EmitOptions controls output directory, format selection, and container image tag.
type EmitOptions struct {
	OutDir   string
	Format   EmitFormat // Default: FormatAll
	ImageRef string     // Default: "ghcr.io/vantbhp/magic-box-mesh:<version>"
}

// EmittedFile describes one generated artifact and its deterministic integrity metadata.
type EmittedFile struct {
	Path   string `json:"path"`
	Kind   string `json:"kind"` // "compose" | "env_example" | "mesh_config" | "ssh_bootstrap" | "ssh_verify" | "systemd_unit" | "tailscale_acl" | "tailscale_up" | "manifest"
	Mode   uint32 `json:"mode"`
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// EmitResult summarizes all files written during an Emit invocation.
type EmitResult struct {
	MeshName string        `json:"mesh_name"`
	OutDir   string        `json:"out_dir"`
	Format   EmitFormat    `json:"format"`
	Files    []EmittedFile `json:"files"`
}

type plannedArtifact struct {
	RelPath string
	Kind    string
	Mode    os.FileMode
	Content []byte
}

type emitManifest struct {
	SchemaVersion string        `json:"schema_version"`
	SPDXLicense   string        `json:"spdx_license"`
	Generator     string        `json:"generator"`
	MeshName      string        `json:"mesh_name"`
	ClusterID     string        `json:"cluster_id"`
	Format        EmitFormat    `json:"format"`
	Files         []EmittedFile `json:"files"`
}
