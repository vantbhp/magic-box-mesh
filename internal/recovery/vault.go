// SPDX-License-Identifier: Apache-2.0

// Package recovery implements Layer-1 air-gapped Golden Vault cryptographic snapshots,
// tamper and drift verification, and tiered autonomous failover with anti-flap failback.
package recovery

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"go.yaml.in/yaml/v3"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const (
	// VaultSchemaVersion is the canonical wire schema identifier for Golden Vault files.
	VaultSchemaVersion = "magic-box-vault/v1"
	// MaxVaultFileBytes bounds Golden Vault JSON files loaded from disk or HTTP.
	MaxVaultFileBytes int64 = 4 * 1024 * 1024
)

// Sentinel errors returned by Golden Vault creation, verification, and decoding.
var (
	ErrNilVault          = errors.New("recovery: nil golden vault")
	ErrVaultTampered     = errors.New("recovery: golden vault integrity check failed")
	ErrInvalidMeshConfig = errors.New("recovery: invalid mesh configuration")
)

// ArtifactDigest pins immutable model weight, engine image, and evaluation baseline hashes
// inside an air-gapped Golden Vault snapshot.
type ArtifactDigest struct {
	ModelID            string `json:"model_id"`
	HFRepo             string `json:"hf_repo,omitempty"`
	HFRevision         string `json:"hf_revision,omitempty"`
	WeightsSHA256      string `json:"weights_sha256,omitempty"`
	EngineImageDigest  string `json:"engine_image_digest,omitempty"`
	EvalBaselineSHA256 string `json:"eval_baseline_sha256,omitempty"`
}

// GoldenVault is a self-verifying, air-gapped snapshot of a validated MeshConfig and
// its associated artifact digests protected by a canonical SHA-256 root digest.
type GoldenVault struct {
	SchemaVersion    string           `json:"schema_version"`
	CreatedAtUTC     string           `json:"created_at_utc"`
	ClusterID        string           `json:"cluster_id"`
	MeshName         string           `json:"mesh_name"`
	MeshConfigSHA256 string           `json:"mesh_config_sha256"`
	MeshYAMLB64      string           `json:"mesh_yaml_b64"`
	ArtifactDigests  []ArtifactDigest `json:"artifact_digests,omitempty"`
	VaultSHA256      string           `json:"vault_sha256"`
}

// VerifyResult reports structured tamper and configuration drift verification results.
type VerifyResult struct {
	Valid               bool     `json:"valid"`
	Tampered            bool     `json:"tampered"`
	ConfigDrift         bool     `json:"config_drift"`
	ExpectedSHA256      string   `json:"expected_sha256"`
	ActualSHA256        string   `json:"actual_sha256"`
	ExpectedVaultSHA256 string   `json:"expected_vault_sha256"`
	ActualVaultSHA256   string   `json:"actual_vault_sha256"`
	ClusterID           string   `json:"cluster_id,omitempty"`
	MeshName            string   `json:"mesh_name,omitempty"`
	Reasons             []string `json:"reasons,omitempty"`
}

// CanonicalMeshYAML marshals cfg into deterministic canonical YAML bytes.
func CanonicalMeshYAML(cfg *planner.MeshConfig) ([]byte, error) {
	if cfg == nil {
		return nil, fmt.Errorf("%w: nil mesh config", ErrInvalidMeshConfig)
	}
	raw, err := yaml.Marshal(cfg)
	if err != nil {
		return nil, fmt.Errorf("marshal canonical mesh YAML: %w", err)
	}
	return raw, nil
}

// ComputeMeshConfigSHA256 returns the deterministic lowercase SHA-256 hex digest of cfg's
// canonical YAML representation, or an empty string if cfg is nil.
func ComputeMeshConfigSHA256(cfg *planner.MeshConfig) string {
	raw, err := CanonicalMeshYAML(cfg)
	if err != nil {
		return ""
	}
	return sha256Hex(raw)
}

// ComputeVaultSHA256 computes the deterministic canonical SHA-256 hex digest over v
// with vault_sha256 cleared and artifact_digests sorted canonically.
func ComputeVaultSHA256(v GoldenVault) string {
	canonical := v
	canonical.VaultSHA256 = ""
	canonical.ArtifactDigests = sortArtifactDigests(v.ArtifactDigests)

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(canonical); err != nil {
		return ""
	}
	raw := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	return sha256Hex(raw)
}

// CreateGoldenVault validates rawMeshYAML fail-closed via planner.ParseConfig and
// planner.Validate, encodes canonical mesh YAML bytes, and seals the vault with SHA-256.
func CreateGoldenVault(rawMeshYAML []byte, artifacts []ArtifactDigest, now time.Time) (*GoldenVault, error) {
	if len(bytes.TrimSpace(rawMeshYAML)) == 0 {
		return nil, fmt.Errorf("%w: empty mesh YAML", ErrInvalidMeshConfig)
	}
	cfg, err := planner.ParseConfig(rawMeshYAML)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidMeshConfig, err)
	}
	if err := checkMeshValidationErrors(cfg); err != nil {
		return nil, err
	}

	canonYAML, err := CanonicalMeshYAML(cfg)
	if err != nil {
		return nil, err
	}

	if now.IsZero() {
		now = time.Now().UTC()
	}

	vault := &GoldenVault{
		SchemaVersion:    VaultSchemaVersion,
		CreatedAtUTC:     now.UTC().Format(time.RFC3339),
		ClusterID:        cfg.Metadata.ClusterID,
		MeshName:         cfg.Metadata.Name,
		MeshConfigSHA256: sha256Hex(canonYAML),
		MeshYAMLB64:      base64.StdEncoding.EncodeToString(canonYAML),
		ArtifactDigests:  sortArtifactDigests(artifacts),
	}
	vault.VaultSHA256 = ComputeVaultSHA256(*vault)
	return vault, nil
}

// VerifyGoldenVault checks schema version, vault root digest integrity, embedded YAML
// digest consistency, and optional live mesh YAML drift detection.
func VerifyGoldenVault(v *GoldenVault, liveMeshYAML []byte) (*VerifyResult, error) {
	if v == nil {
		return nil, ErrNilVault
	}

	expectedMeshSHA := strings.ToLower(strings.TrimSpace(v.MeshConfigSHA256))
	expectedVaultSHA := strings.ToLower(strings.TrimSpace(v.VaultSHA256))
	actualVaultSHA := ComputeVaultSHA256(*v)

	res := &VerifyResult{
		ExpectedSHA256:      expectedMeshSHA,
		ExpectedVaultSHA256: expectedVaultSHA,
		ActualVaultSHA256:   actualVaultSHA,
		ClusterID:           v.ClusterID,
		MeshName:            v.MeshName,
	}

	if v.SchemaVersion != VaultSchemaVersion {
		res.Tampered = true
		res.Reasons = append(res.Reasons,
			fmt.Sprintf("unsupported schema_version %q (expected %q)", v.SchemaVersion, VaultSchemaVersion))
	}

	if expectedVaultSHA == "" || !constantTimeHexEqual(expectedVaultSHA, actualVaultSHA) {
		res.Tampered = true
		res.Reasons = append(res.Reasons,
			fmt.Sprintf("vault_sha256 mismatch: expected %q, computed %q", expectedVaultSHA, actualVaultSHA))
	}

	decoded, decErr := base64.StdEncoding.DecodeString(strings.TrimSpace(v.MeshYAMLB64))
	if decErr != nil || len(decoded) == 0 {
		res.Tampered = true
		if decErr != nil {
			res.Reasons = append(res.Reasons, fmt.Sprintf("invalid mesh_yaml_b64 encoding: %v", decErr))
		} else {
			res.Reasons = append(res.Reasons, "mesh_yaml_b64 decoded to empty payload")
		}
	} else {
		decodedSHA := sha256Hex(decoded)
		res.ActualSHA256 = decodedSHA
		if expectedMeshSHA == "" || !constantTimeHexEqual(expectedMeshSHA, decodedSHA) {
			res.Tampered = true
			res.Reasons = append(res.Reasons,
				fmt.Sprintf("mesh_config_sha256 mismatch against decoded YAML: expected %q, got %q", expectedMeshSHA, decodedSHA))
		}
	}

	if liveMeshYAML != nil {
		liveSHA, liveErr := computeLiveMeshYAMLSHA256(liveMeshYAML)
		res.ActualSHA256 = liveSHA
		if liveErr != nil {
			res.ConfigDrift = true
			res.Reasons = append(res.Reasons, fmt.Sprintf("live mesh config invalid: %v", liveErr))
		} else if expectedMeshSHA == "" || !constantTimeHexEqual(expectedMeshSHA, liveSHA) {
			res.ConfigDrift = true
			res.Reasons = append(res.Reasons,
				fmt.Sprintf("live mesh config drift detected: expected %s, got %s", expectedMeshSHA, liveSHA))
		}
	}

	res.Valid = !res.Tampered && !res.ConfigDrift && len(res.Reasons) == 0
	return res, nil
}

// DecodeAndValidateMesh verifies vault cryptographic integrity fail-closed, decodes the
// embedded YAML, and validates it through planner.ParseConfig and planner.Validate.
func DecodeAndValidateMesh(v *GoldenVault) (*planner.MeshConfig, []byte, error) {
	res, err := VerifyGoldenVault(v, nil)
	if err != nil {
		return nil, nil, err
	}
	if res.Tampered || !res.Valid {
		return nil, nil, fmt.Errorf("%w: %s", ErrVaultTampered, strings.Join(res.Reasons, "; "))
	}

	rawYAML, err := base64.StdEncoding.DecodeString(strings.TrimSpace(v.MeshYAMLB64))
	if err != nil {
		return nil, nil, fmt.Errorf("%w: decode mesh_yaml_b64: %w", ErrVaultTampered, err)
	}

	cfg, err := planner.ParseConfig(rawYAML)
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %w", ErrInvalidMeshConfig, err)
	}
	if err := checkMeshValidationErrors(cfg); err != nil {
		return nil, nil, err
	}

	if cfg.Metadata.Name != v.MeshName || cfg.Metadata.ClusterID != v.ClusterID {
		return nil, nil, fmt.Errorf("%w: vault metadata (%s/%s) does not match embedded mesh metadata (%s/%s)",
			ErrVaultTampered, v.MeshName, v.ClusterID, cfg.Metadata.Name, cfg.Metadata.ClusterID)
	}

	return cfg, rawYAML, nil
}

// VerifyGoldenVaultAgainstConfig verifies v fail-closed (tamper check + embedded mesh
// validation) and confirms constant-time equality between v.MeshConfigSHA256 and
// ComputeMeshConfigSHA256(cfg).
func VerifyGoldenVaultAgainstConfig(v *GoldenVault, cfg *planner.MeshConfig) error {
	if v == nil {
		return ErrNilVault
	}
	if cfg == nil {
		return fmt.Errorf("%w: nil mesh config", ErrInvalidMeshConfig)
	}
	if _, _, err := DecodeAndValidateMesh(v); err != nil {
		return err
	}

	expectedMeshSHA := strings.ToLower(strings.TrimSpace(v.MeshConfigSHA256))
	actualMeshSHA := strings.ToLower(strings.TrimSpace(ComputeMeshConfigSHA256(cfg)))
	if !constantTimeHexEqual(expectedMeshSHA, actualMeshSHA) {
		return fmt.Errorf("%w: live mesh_config_sha256 (%s) does not match golden vault mesh_config_sha256 (%s)",
			ErrVaultTampered, actualMeshSHA, expectedMeshSHA)
	}
	return nil
}

// LoadGoldenVault reads and strictly decodes a GoldenVault JSON file from disk.
func LoadGoldenVault(path string) (*GoldenVault, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open golden vault %q: %w", path, err)
	}
	defer func() {
		_ = f.Close()
	}()

	if fi, statErr := f.Stat(); statErr == nil && fi.Size() > MaxVaultFileBytes {
		return nil, fmt.Errorf("golden vault %q exceeds maximum size of %d bytes", path, MaxVaultFileBytes)
	}

	raw, err := io.ReadAll(io.LimitReader(f, MaxVaultFileBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read golden vault %q: %w", path, err)
	}
	if int64(len(raw)) > MaxVaultFileBytes {
		return nil, fmt.Errorf("golden vault %q exceeds maximum size of %d bytes", path, MaxVaultFileBytes)
	}

	return ParseGoldenVault(raw)
}

// ParseGoldenVault strictly decodes GoldenVault JSON bytes rejecting unknown fields.
func ParseGoldenVault(raw []byte) (*GoldenVault, error) {
	if int64(len(raw)) > MaxVaultFileBytes {
		return nil, fmt.Errorf("golden vault payload exceeds maximum size of %d bytes", MaxVaultFileBytes)
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, fmt.Errorf("%w: empty vault JSON", ErrVaultTampered)
	}

	var vault GoldenVault
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&vault); err != nil {
		return nil, fmt.Errorf("decode golden vault JSON: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("unexpected trailing data in golden vault JSON")
	}
	return &vault, nil
}

// SaveGoldenVault writes v to path as canonical formatted JSON with owner-only permissions.
func SaveGoldenVault(path string, v *GoldenVault) error {
	if v == nil {
		return ErrNilVault
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o750); err != nil {
			return fmt.Errorf("create vault output directory %q: %w", dir, err)
		}
	}

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return fmt.Errorf("encode golden vault JSON: %w", err)
	}

	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		return fmt.Errorf("write golden vault %q: %w", path, err)
	}
	return nil
}

func checkMeshValidationErrors(cfg *planner.MeshConfig) error {
	violations := planner.Validate(cfg)
	var errMsgs []string
	for _, v := range violations {
		if v.Severity == planner.SeverityError {
			errMsgs = append(errMsgs, fmt.Sprintf("%s [%s]: %s", v.Code, v.Scope, v.Message))
		}
	}
	if len(errMsgs) > 0 {
		return fmt.Errorf("%w (%d validation error(s)): %s", ErrInvalidMeshConfig, len(errMsgs), strings.Join(errMsgs, "; "))
	}
	return nil
}

func computeLiveMeshYAMLSHA256(liveMeshYAML []byte) (string, error) {
	cfg, err := planner.ParseConfig(liveMeshYAML)
	if err != nil {
		return sha256Hex(liveMeshYAML), err
	}
	canon, err := CanonicalMeshYAML(cfg)
	if err != nil {
		return sha256Hex(liveMeshYAML), err
	}
	return sha256Hex(canon), nil
}

func sortArtifactDigests(in []ArtifactDigest) []ArtifactDigest {
	if len(in) == 0 {
		return nil
	}
	out := slices.Clone(in)
	slices.SortFunc(out, func(a, b ArtifactDigest) int {
		if c := cmp.Compare(a.ModelID, b.ModelID); c != 0 {
			return c
		}
		if c := cmp.Compare(a.HFRepo, b.HFRepo); c != 0 {
			return c
		}
		if c := cmp.Compare(a.HFRevision, b.HFRevision); c != 0 {
			return c
		}
		if c := cmp.Compare(a.WeightsSHA256, b.WeightsSHA256); c != 0 {
			return c
		}
		if c := cmp.Compare(a.EngineImageDigest, b.EngineImageDigest); c != 0 {
			return c
		}
		return cmp.Compare(a.EvalBaselineSHA256, b.EvalBaselineSHA256)
	})
	return out
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func constantTimeHexEqual(a, b string) bool {
	if len(a) == 0 || len(a) != len(b) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1
}
