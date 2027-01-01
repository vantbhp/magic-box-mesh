// SPDX-License-Identifier: Apache-2.0

package doctor_test

import (
	"context"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/doctor"
	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestGate2_G4LoopbackMockAcceptsLoopbackTailscaleIP(t *testing.T) {
	ctx := context.Background()

	for _, ip := range []string{"127.0.0.1", "::1"} {
		cfg := validTailscaleConfig(t)
		cfg.Network.Mode = planner.NetworkLoopbackMock
		cfg.Network.ListenDataPlane = "127.0.0.1:8080"
		cfg.Network.ListenAdmin = "127.0.0.1:9090"
		cfg.Network.AllowedCIDRs = []string{"127.0.0.0/8", "::1/128"}
		cfg.Network.Tailscale = nil
		cfg.Nodes[0].TailscaleIP = ip
		cfg.Pools[0].Slices[0].Endpoint = "http://127.0.0.1:30001"

		report, err := doctor.Run(ctx, cfg, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
		if err != nil {
			t.Fatalf("doctor.Run(%s) error: %v", ip, err)
		}
		if got := checkByID(t, report, doctor.CheckIDNetworkPost); got.Status != doctor.StatusPass {
			t.Fatalf("MESH-DOC-03 with loopback_mock tailscale_ip=%q = %s (%s), want PASS", ip, got.Status, got.Detail)
		}
	}

	// Non-loopback public IP in loopback_mock MUST still fail MESH-DOC-03.
	cfgBad := validTailscaleConfig(t)
	cfgBad.Network.Mode = planner.NetworkLoopbackMock
	cfgBad.Network.ListenDataPlane = "127.0.0.1:8080"
	cfgBad.Network.ListenAdmin = "127.0.0.1:9090"
	cfgBad.Network.AllowedCIDRs = []string{"127.0.0.0/8"}
	cfgBad.Network.Tailscale = nil
	cfgBad.Nodes[0].TailscaleIP = "8.8.8.8"
	cfgBad.Pools[0].Slices[0].Endpoint = "http://127.0.0.1:30001"

	reportBad, err := doctor.Run(ctx, cfgBad, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
	if err != nil {
		t.Fatalf("doctor.Run(8.8.8.8) error: %v", err)
	}
	if got := checkByID(t, reportBad, doctor.CheckIDNetworkPost); got.Status != doctor.StatusFail {
		t.Fatalf("MESH-DOC-03 with public tailscale_ip=8.8.8.8 = %s, want FAIL", got.Status)
	}
}

func TestGate2_G8DoctorRejectsNonLoopbackAdminWithoutAuth(t *testing.T) {
	ctx := context.Background()

	cfg := validTailscaleConfig(t)
	cfg.Network.ListenAdmin = "100.64.0.10:9090"
	cfg.Network.AllowPrivateAdmin = true
	cfg.Network.Auth = nil

	report, err := doctor.Run(ctx, cfg, doctor.Options{MockEnv: doctor.MockTailscaleHealthy})
	if err != nil {
		t.Fatalf("doctor.Run error: %v", err)
	}
	if got := checkByID(t, report, doctor.CheckIDBindSecurity); got.Status != doctor.StatusFail {
		t.Fatalf("MESH-DOC-02 for non-loopback admin without auth = %s (%s), want FAIL", got.Status, got.Detail)
	}
}
