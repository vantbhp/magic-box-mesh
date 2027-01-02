// SPDX-License-Identifier: Apache-2.0

package recovery

import (
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func loadPresetBytes(t *testing.T, filename string) []byte {
	t.Helper()
	p := filepath.Join("..", "..", "configs", "meshes", filename)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read preset %s: %v", filename, err)
	}
	return raw
}

func TestVault_CreateVerifyDeterminismTamperAndDrift(t *testing.T) {
	now := time.Date(2027, 1, 2, 18, 0, 0, 0, time.UTC)

	t.Run("flagship_presets_roundtrip_canonical_sha256", func(t *testing.T) {
		for _, preset := range []string{
			"flamo_heterogeneous_3vendor.yaml",
			"brev_b300_h100nvl_tiered.yaml",
			"canary_surgical_patch.yaml",
		} {
			raw := loadPresetBytes(t, preset)
			artsA := []ArtifactDigest{
				{
					ModelID:            "model-b",
					HFRepo:             "org/model-b",
					HFRevision:         "rev2",
					WeightsSHA256:      strings.Repeat("b", 64),
					EngineImageDigest:  "sha256:" + strings.Repeat("2", 64),
					EvalBaselineSHA256: strings.Repeat("e", 64),
				},
				{
					ModelID:            "model-a",
					HFRepo:             "org/model-a",
					HFRevision:         "rev1",
					WeightsSHA256:      strings.Repeat("a", 64),
					EngineImageDigest:  "sha256:" + strings.Repeat("1", 64),
					EvalBaselineSHA256: strings.Repeat("d", 64),
				},
			}
			artsReversed := []ArtifactDigest{artsA[1], artsA[0]}

			v1, err := CreateGoldenVault(raw, artsA, now)
			if err != nil {
				t.Fatalf("CreateGoldenVault(%s) failed: %v", preset, err)
			}
			v2, err := CreateGoldenVault(raw, artsReversed, now)
			if err != nil {
				t.Fatalf("CreateGoldenVault(%s reversed) failed: %v", preset, err)
			}
			if v1.SchemaVersion != VaultSchemaVersion {
				t.Fatalf("schema_version = %q, want %q", v1.SchemaVersion, VaultSchemaVersion)
			}
			if v1.VaultSHA256 == "" || v1.VaultSHA256 != v2.VaultSHA256 {
				t.Fatalf("expected deterministic identical VaultSHA256 regardless of artifact input order: %q vs %q", v1.VaultSHA256, v2.VaultSHA256)
			}
			if v1.MeshConfigSHA256 != v2.MeshConfigSHA256 {
				t.Fatalf("MeshConfigSHA256 mismatch: %q vs %q", v1.MeshConfigSHA256, v2.MeshConfigSHA256)
			}

			// Verify with matching live YAML -> Valid=true, Tampered=false, ConfigDrift=false.
			res, err := VerifyGoldenVault(v1, raw)
			if err != nil {
				t.Fatalf("VerifyGoldenVault(%s): %v", preset, err)
			}
			if !res.Valid || res.Tampered || res.ConfigDrift || len(res.Reasons) != 0 {
				t.Fatalf("expected clean verify for %s, got %+v", preset, res)
			}

			// DecodeAndValidateMesh must return a valid MeshConfig whose ComputeMeshConfigSHA256 matches v1.MeshConfigSHA256.
			cfg, decodedBytes, err := DecodeAndValidateMesh(v1)
			if err != nil {
				t.Fatalf("DecodeAndValidateMesh(%s): %v", preset, err)
			}
			if len(decodedBytes) == 0 {
				t.Fatalf("DecodeAndValidateMesh(%s) returned empty bytes", preset)
			}
			if got := ComputeMeshConfigSHA256(cfg); got != v1.MeshConfigSHA256 {
				t.Fatalf("roundtrip ComputeMeshConfigSHA256(%s) = %q, want %q", preset, got, v1.MeshConfigSHA256)
			}

			// Save and Load roundtrip.
			outPath := filepath.Join(t.TempDir(), preset+".vault.json")
			if err := SaveGoldenVault(outPath, v1); err != nil {
				t.Fatalf("SaveGoldenVault: %v", err)
			}
			loaded, err := LoadGoldenVault(outPath)
			if err != nil {
				t.Fatalf("LoadGoldenVault: %v", err)
			}
			resLoaded, err := VerifyGoldenVault(loaded, raw)
			if err != nil || !resLoaded.Valid {
				t.Fatalf("loaded vault verify failed: err=%v res=%+v", err, resLoaded)
			}
		}
	})

	t.Run("rejects_invalid_mesh_config_fail_closed", func(t *testing.T) {
		if _, err := CreateGoldenVault([]byte("not: [valid"), nil, now); !errors.Is(err, ErrInvalidMeshConfig) {
			t.Fatalf("expected ErrInvalidMeshConfig for invalid YAML syntax, got %v", err)
		}

		negPath := filepath.Join("..", "..", "tests", "fixtures", "negative_public_bind.yaml")
		negRaw, err := os.ReadFile(negPath)
		if err != nil {
			t.Fatalf("read negative fixture: %v", err)
		}
		if _, err := CreateGoldenVault(negRaw, nil, now); !errors.Is(err, ErrInvalidMeshConfig) {
			t.Fatalf("expected ErrInvalidMeshConfig for failing MESH-GUARD fixture, got %v", err)
		}
	})

	t.Run("detects_tampering_across_all_fields", func(t *testing.T) {
		raw := loadPresetBytes(t, "brev_b300_h100nvl_tiered.yaml")
		base, err := CreateGoldenVault(raw, []ArtifactDigest{
			{ModelID: "m1", WeightsSHA256: strings.Repeat("c", 64)},
		}, now)
		if err != nil {
			t.Fatalf("CreateGoldenVault: %v", err)
		}

		cases := []struct {
			name   string
			mutate func(v *GoldenVault)
		}{
			{
				name:   "tampered_schema_version",
				mutate: func(v *GoldenVault) { v.SchemaVersion = "magic-box-vault/v99" },
			},
			{
				name:   "tampered_cluster_id",
				mutate: func(v *GoldenVault) { v.ClusterID = "evil-cluster" },
			},
			{
				name:   "tampered_mesh_name",
				mutate: func(v *GoldenVault) { v.MeshName = "evil-mesh" },
			},
			{
				name:   "tampered_artifact_digest",
				mutate: func(v *GoldenVault) { v.ArtifactDigests[0].WeightsSHA256 = strings.Repeat("f", 64) },
			},
			{
				name: "tampered_mesh_yaml_b64",
				mutate: func(v *GoldenVault) {
					v.MeshYAMLB64 = base64.StdEncoding.EncodeToString([]byte("apiVersion: mutated\n"))
				},
			},
			{
				name:   "tampered_mesh_config_sha256",
				mutate: func(v *GoldenVault) { v.MeshConfigSHA256 = strings.Repeat("0", 64) },
			},
			{
				name:   "tampered_vault_sha256",
				mutate: func(v *GoldenVault) { v.VaultSHA256 = strings.Repeat("9", 64) },
			},
			{
				name: "forged_vault_sha_with_mismatched_mesh_sha",
				mutate: func(v *GoldenVault) {
					v.MeshConfigSHA256 = strings.Repeat("1", 64)
					v.VaultSHA256 = ComputeVaultSHA256(*v)
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cp := *base
				cp.ArtifactDigests = append([]ArtifactDigest(nil), base.ArtifactDigests...)
				tc.mutate(&cp)

				res, verifyErr := VerifyGoldenVault(&cp, nil)
				if verifyErr != nil {
					t.Fatalf("VerifyGoldenVault returned unexpected error: %v", verifyErr)
				}
				if res.Valid || !res.Tampered || len(res.Reasons) == 0 {
					t.Fatalf("expected Tampered=true Valid=false, got %+v", res)
				}

				if _, _, decErr := DecodeAndValidateMesh(&cp); !errors.Is(decErr, ErrVaultTampered) {
					t.Fatalf("expected ErrVaultTampered from DecodeAndValidateMesh, got %v", decErr)
				}
			})
		}
	})

	t.Run("detects_live_config_drift", func(t *testing.T) {
		raw := loadPresetBytes(t, "brev_b300_h100nvl_tiered.yaml")
		vault, err := CreateGoldenVault(raw, nil, now)
		if err != nil {
			t.Fatalf("CreateGoldenVault: %v", err)
		}

		driftedYAML := strings.Replace(string(raw), "priority: 10", "priority: 77", 1)
		if driftedYAML == string(raw) {
			t.Fatalf("test fixture replacement did not mutate YAML")
		}

		res, err := VerifyGoldenVault(vault, []byte(driftedYAML))
		if err != nil {
			t.Fatalf("VerifyGoldenVault drift: %v", err)
		}
		if res.Valid || res.Tampered || !res.ConfigDrift {
			t.Fatalf("expected Valid=false Tampered=false ConfigDrift=true, got %+v", res)
		}
		if res.ExpectedSHA256 != vault.MeshConfigSHA256 || res.ActualSHA256 == res.ExpectedSHA256 {
			t.Fatalf("expected distinct SHA-256 hashes on drift: expected=%s actual=%s", res.ExpectedSHA256, res.ActualSHA256)
		}
		if len(res.Reasons) == 0 {
			t.Fatalf("expected non-empty drift reasons")
		}

		// Invalid live YAML also reports ConfigDrift=true fail-closed.
		resBad, err := VerifyGoldenVault(vault, []byte("broken: [yaml"))
		if err != nil {
			t.Fatalf("VerifyGoldenVault invalid live YAML: %v", err)
		}
		if resBad.Valid || !resBad.ConfigDrift {
			t.Fatalf("expected ConfigDrift=true for invalid live YAML, got %+v", resBad)
		}
	})
}

func TestTierManager_FailoverAntiFlapHoldAndManualDrill(t *testing.T) {
	var clkMu sync.Mutex
	now := time.Date(2027, 1, 2, 18, 0, 0, 0, time.UTC)
	clock := func() time.Time {
		clkMu.Lock()
		defer clkMu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		clkMu.Lock()
		now = now.Add(d)
		clkMu.Unlock()
	}

	if got := NormalizeRecoveryRole(""); got != planner.RecoveryRolePrimary {
		t.Fatalf("NormalizeRecoveryRole(\"\") = %q, want primary", got)
	}
	if got := EffectiveHoldSec(nil); got != DefaultFailbackHoldSec {
		t.Fatalf("EffectiveHoldSec(nil) = %d, want %d", got, DefaultFailbackHoldSec)
	}

	cfg := &planner.MeshConfig{
		Routing: planner.RoutingConfig{RecoveryFailbackHoldSec: 30},
		Models:  []planner.ModelConfig{{ModelID: "vaegis-4b"}},
	}
	tm := NewTierManager(cfg, clock)

	// 1. Steady state: primary healthy -> stays primary with 0 transitions.
	role, tr := tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleStandbyDR:      true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRolePrimary || tr != nil {
		t.Fatalf("steady state = (%s, %+v), want (primary, nil)", role, tr)
	}

	// 2. Primary dies -> immediate promotion to standby_dr.
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        false,
		planner.RecoveryRoleStandbyDR:      true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleStandbyDR || tr == nil || tr.FromRole != planner.RecoveryRolePrimary || tr.ToRole != planner.RecoveryRoleStandbyDR {
		t.Fatalf("primary outage = (%s, %+v), want transition primary->standby_dr", role, tr)
	}

	// 3. Standby DR dies -> immediate promotion to edge_autonomous.
	advance(5 * time.Second)
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        false,
		planner.RecoveryRoleStandbyDR:      false,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr == nil || tr.FromRole != planner.RecoveryRoleStandbyDR || tr.ToRole != planner.RecoveryRoleEdgeAutonomous {
		t.Fatalf("standby outage = (%s, %+v), want transition standby_dr->edge_autonomous", role, tr)
	}

	// 4. Primary recovers: anti-flap hold starts at t=5s -> stays on edge_autonomous while < 30s elapsed.
	advance(5 * time.Second) // t=10s
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr != nil {
		t.Fatalf("first healthy observation must hold on edge_autonomous, got (%s, %+v)", role, tr)
	}
	st, ok := tm.ModelStatus("vaegis-4b")
	if !ok || st.PrimaryHealthySince.IsZero() {
		t.Fatalf("expected PrimaryHealthySince set on first healthy observation, got %+v", st)
	}

	advance(20 * time.Second) // 20s < 30s hold
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr != nil {
		t.Fatalf("at 20s (<30s hold) must still stay on edge_autonomous, got (%s, %+v)", role, tr)
	}

	// 5. Primary flickers unhealthy at 20s -> MUST reset PrimaryHealthySince to zero!
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        false,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr != nil {
		t.Fatalf("primary flicker must stay on edge_autonomous, got (%s, %+v)", role, tr)
	}
	st, _ = tm.ModelStatus("vaegis-4b")
	if !st.PrimaryHealthySince.IsZero() {
		t.Fatalf("expected PrimaryHealthySince reset to zero on flicker, got %+v", st.PrimaryHealthySince)
	}

	// 6. Primary recovers again -> requires FULL 30s from the new healthy observation!
	advance(5 * time.Second) // t=35s (new healthy start)
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr != nil {
		t.Fatalf("new healthy start must stay on edge_autonomous, got (%s, %+v)", role, tr)
	}

	advance(29 * time.Second) // 29s < 30s
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr != nil {
		t.Fatalf("at 29s (<30s) must stay on edge_autonomous, got (%s, %+v)", role, tr)
	}

	advance(1 * time.Second) // 30s >= 30s -> automatic failback!
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRolePrimary || tr == nil || tr.FromRole != planner.RecoveryRoleEdgeAutonomous || tr.ToRole != planner.RecoveryRolePrimary {
		t.Fatalf("at 30s hold elapsed expected automatic failback to primary, got (%s, %+v)", role, tr)
	}

	// 7. Manual DR drill ForceFailover & ForceFailback + error guards.
	if err := tm.ForceFailover("unknown-model", planner.RecoveryRoleStandbyDR, "drill"); !errors.Is(err, ErrUnknownModel) {
		t.Fatalf("expected ErrUnknownModel, got %v", err)
	}
	if err := tm.ForceFailover("vaegis-4b", planner.RecoveryRole("bogus"), "drill"); !errors.Is(err, ErrInvalidRecoveryRole) {
		t.Fatalf("expected ErrInvalidRecoveryRole, got %v", err)
	}
	if err := tm.ForceFailover("vaegis-4b", planner.RecoveryRoleEdgeAutonomous, "quarterly_dr_drill"); err != nil {
		t.Fatalf("ForceFailover: %v", err)
	}
	role, tr = tm.SelectActiveTier("vaegis-4b", map[planner.RecoveryRole]bool{
		planner.RecoveryRolePrimary:        true,
		planner.RecoveryRoleStandbyDR:      true,
		planner.RecoveryRoleEdgeAutonomous: true,
	})
	if role != planner.RecoveryRoleEdgeAutonomous || tr != nil {
		t.Fatalf("manual drill must keep routing to edge_autonomous while primary healthy, got (%s, %+v)", role, tr)
	}

	if err := tm.ForceFailback("vaegis-4b", "drill_complete"); err != nil {
		t.Fatalf("ForceFailback: %v", err)
	}
	st, _ = tm.ModelStatus("vaegis-4b")
	if st.ActiveTier != planner.RecoveryRolePrimary || st.ForcedTier != "" {
		t.Fatalf("ForceFailback must clear ForcedTier and restore primary, got %+v", st)
	}

	// 8. RecordRollback + StatusSnapshot + MetricsSnapshot + active_vault_sha256 contract.
	bootVaultSHA := strings.Repeat("a", 64)
	tm.SetActiveVaultSHA256(bootVaultSHA)
	if got := tm.ActiveVaultSHA256(); got != bootVaultSHA {
		t.Fatalf("ActiveVaultSHA256() = %q, want %q", got, bootVaultSHA)
	}
	bootSnap := tm.StatusSnapshot(strings.Repeat("b", 64))
	if bootSnap.ActiveVaultSHA256 != bootVaultSHA {
		t.Fatalf("StatusSnapshot().ActiveVaultSHA256 = %q, want %q", bootSnap.ActiveVaultSHA256, bootVaultSHA)
	}

	rollbackVaultSHA := strings.Repeat("1", 64)
	tm.RecordRollback(rollbackVaultSHA, strings.Repeat("2", 64), "rollback_test")
	snap := tm.StatusSnapshot(strings.Repeat("2", 64))
	if snap.RollbackCount != 1 || snap.LastRollback == nil || snap.LastRollback.Reason != "rollback_test" {
		t.Fatalf("unexpected rollback status snapshot: %+v", snap)
	}
	if snap.ActiveVaultSHA256 != rollbackVaultSHA || tm.ActiveVaultSHA256() != rollbackVaultSHA {
		t.Fatalf("RecordRollback must update ActiveVaultSHA256 atomically: snap=%q getter=%q want=%q",
			snap.ActiveVaultSHA256, tm.ActiveVaultSHA256(), rollbackVaultSHA)
	}
	metrics := tm.MetricsSnapshot()
	if metrics.RollbackCount != 1 || len(metrics.Failovers) == 0 || len(metrics.ActiveTiers) != 1 {
		t.Fatalf("unexpected recovery metrics snapshot: %+v", metrics)
	}
}

func TestV015_VerifyGoldenVaultAgainstConfig(t *testing.T) {
	raw := loadPresetBytes(t, "brev_b300_h100nvl_tiered.yaml")
	cfg, err := planner.ParseConfig(raw)
	if err != nil {
		t.Fatalf("ParseConfig: %v", err)
	}
	vault, err := CreateGoldenVault(raw, nil, time.Date(2027, 1, 2, 18, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("CreateGoldenVault: %v", err)
	}

	if err := VerifyGoldenVaultAgainstConfig(vault, cfg); err != nil {
		t.Fatalf("VerifyGoldenVaultAgainstConfig matching config failed: %v", err)
	}

	tampered := *vault
	tampered.ClusterID = "evil-cluster"
	if err := VerifyGoldenVaultAgainstConfig(&tampered, cfg); !errors.Is(err, ErrVaultTampered) {
		t.Fatalf("expected ErrVaultTampered for tampered vault, got %v", err)
	}

	driftedCfg := *cfg
	driftedCfg.Metadata.Name = "drifted-name"
	if err := VerifyGoldenVaultAgainstConfig(vault, &driftedCfg); !errors.Is(err, ErrVaultTampered) {
		t.Fatalf("expected ErrVaultTampered for mismatched mesh_config_sha256, got %v", err)
	}
}

func TestTierManager_ConcurrentRaceSafety(t *testing.T) {
	cfg := &planner.MeshConfig{
		Routing: planner.RoutingConfig{RecoveryFailbackHoldSec: 1},
		Models:  []planner.ModelConfig{{ModelID: "m1"}, {ModelID: "m2"}},
	}
	tm := NewTierManager(cfg, time.Now)

	var wg sync.WaitGroup
	for i := range 16 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := range 50 {
				health := map[planner.RecoveryRole]bool{
					planner.RecoveryRolePrimary:        (id+j)%2 == 0,
					planner.RecoveryRoleStandbyDR:      true,
					planner.RecoveryRoleEdgeAutonomous: true,
				}
				tm.SelectActiveTier("m1", health)
				_ = tm.StatusSnapshot("deadbeef")
				_ = tm.MetricsSnapshot()
				if j%10 == 0 {
					_ = tm.ForceFailover("m2", planner.RecoveryRoleStandbyDR, "race_drill")
					_ = tm.ForceFailback("m2", "race_back")
				}
			}
		}(i)
	}
	wg.Wait()
}
