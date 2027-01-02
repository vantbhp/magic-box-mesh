// SPDX-License-Identifier: Apache-2.0

package planner_test

import (
	"context"
	"net"
	"strings"
	"testing"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

func TestV015_AllowedEgressDomainsGuard10Validation(t *testing.T) {
	t.Run("default_empty_rejects_fqdn_endpoint_fail_closed", func(t *testing.T) {
		cfg := mustParseValid(t)
		if len(cfg.Network.AllowedEgressDomains) != 0 {
			t.Fatalf("expected default AllowedEgressDomains empty, got %v", cfg.Network.AllowedEgressDomains)
		}
		cfg.Pools[0].Slices[0].Endpoint = "https://my-app.westus3.azurecontainerapps.io"
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-10 error for FQDN when allowed_egress_domains is empty, got %+v", vs)
		}
	})

	t.Run("http_scheme_to_allowlisted_egress_domain_rejected", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Network.AllowedEgressDomains = []string{"my-app.westus3.azurecontainerapps.io"}
		cfg.Pools[0].Slices[0].Endpoint = "http://my-app.westus3.azurecontainerapps.io"
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-10 error for http:// egress domain, got %+v", vs)
		}
	})

	t.Run("non_allowlisted_domain_and_subdomain_mismatch_rejected", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Network.AllowedEgressDomains = []string{"my-app.westus3.azurecontainerapps.io"}
		cfg.Pools[0].Slices[0].Endpoint = "https://other-app.westus3.azurecontainerapps.io"
		vs := planner.Validate(cfg)
		if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
			t.Fatalf("expected MESH-GUARD-10 error for non-allowlisted domain, got %+v", vs)
		}
	})

	t.Run("invalid_egress_domain_entries_rejected", func(t *testing.T) {
		badEntries := []string{
			"",
			"*.azurecontainerapps.io",
			"https://my-app.example.com",
			"my-app.example.com/v1",
			"my-app.example.com:443",
			"My-App.Example.com",
			" my-app.example.com",
			"my-app.example.com ",
			"my app.example.com",
			"127.0.0.1",
			"169.254.169.254",
			"::1",
			"localhost",
			"sub.localhost",
			"intranet",
			".example.com",
			"example.com.",
			"0177.0.0.1",
			"-bad.example.com",
		}
		for _, entry := range badEntries {
			cfg := mustParseValid(t)
			cfg.Network.AllowedEgressDomains = []string{entry}
			vs := planner.Validate(cfg)
			if !hasViolation(vs, planner.GuardCode10, planner.SeverityError) {
				t.Errorf("allowed_egress_domains entry %q MUST be rejected with MESH-GUARD-10 ERROR, got %+v", entry, vs)
			}
		}
	})

	t.Run("valid_https_exact_allowlisted_domain_passes_validation", func(t *testing.T) {
		cfg := mustParseValid(t)
		cfg.Network.AllowedEgressDomains = []string{"my-app.westus3.azurecontainerapps.io"}
		cfg.Pools[0].Slices[0].Endpoint = "https://my-app.westus3.azurecontainerapps.io"
		vs := planner.Validate(cfg)
		if hasViolation(vs, "", planner.SeverityError) {
			t.Fatalf("valid https allowlisted egress domain failed validation: %+v", vs)
		}
	})
}

func TestV015_SafeDialContextBlocksDNSRebindingAndEnforcesAllowedCIDRs(t *testing.T) {
	var lc net.ListenConfig
	ln, err := lc.Listen(t.Context(), "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen loopback: %v", err)
	}
	defer func() { _ = ln.Close() }()
	_, port, err := net.SplitHostPort(ln.Addr().String())
	if err != nil {
		t.Fatalf("SplitHostPort: %v", err)
	}

	acceptDone := make(chan struct{})
	go func() {
		defer close(acceptDone)
		for {
			conn, aErr := ln.Accept()
			if aErr != nil {
				return
			}
			_ = conn.Close()
		}
	}()

	const targetHost = "egress.example.com"
	targetAddr := net.JoinHostPort(targetHost, port)

	t.Run("blocks_metadata_and_link_local_unconditionally_even_with_wildcard_cidr", func(t *testing.T) {
		forbiddenIPs := []string{
			"169.254.169.254",
			"169.254.0.1",
			"fe80::1",
			"fd00:ec2::254",
			"100.100.100.200",
			"0.0.0.0",
			"::",
		}
		for _, badIP := range forbiddenIPs {
			dialFn := planner.NewSafeDialContext(
				&net.Dialer{},
				[]string{"0.0.0.0/0", "::/0"},
				[]string{targetHost},
				func(_ context.Context, _ string) ([]net.IPAddr, error) {
					return []net.IPAddr{{IP: net.ParseIP(badIP)}}, nil
				},
			)
			conn, dialErr := dialFn(t.Context(), "tcp", targetAddr)
			if dialErr == nil {
				_ = conn.Close()
				t.Fatalf("expected DNS rebinding to %s to be blocked unconditionally", badIP)
			}
			if !strings.Contains(dialErr.Error(), "DNS-rebinding blocked") {
				t.Fatalf("unexpected error for %s: %v", badIP, dialErr)
			}
		}
	})

	t.Run("blocks_resolved_ip_outside_allowed_cidrs", func(t *testing.T) {
		dialFn := planner.NewSafeDialContext(
			&net.Dialer{},
			[]string{"10.0.0.0/8", "127.0.0.0/8"},
			[]string{targetHost},
			func(_ context.Context, _ string) ([]net.IPAddr, error) {
				return []net.IPAddr{{IP: net.ParseIP("203.0.113.10")}}, nil
			},
		)
		conn, dialErr := dialFn(t.Context(), "tcp", targetAddr)
		if dialErr == nil {
			_ = conn.Close()
			t.Fatalf("expected IP 203.0.113.10 outside allowed_cidrs to be blocked")
		}
		if !strings.Contains(dialErr.Error(), "outside network.allowed_cidrs") {
			t.Fatalf("unexpected error: %v", dialErr)
		}
	})

	t.Run("blocks_non_allowlisted_dns_hostname_before_lookup", func(t *testing.T) {
		called := false
		dialFn := planner.NewSafeDialContext(
			&net.Dialer{},
			[]string{"127.0.0.0/8"},
			nil,
			func(_ context.Context, _ string) ([]net.IPAddr, error) {
				called = true
				return []net.IPAddr{{IP: net.ParseIP("127.0.0.1")}}, nil
			},
		)
		conn, dialErr := dialFn(t.Context(), "tcp", targetAddr)
		if dialErr == nil {
			_ = conn.Close()
			t.Fatalf("expected non-allowlisted DNS host to fail closed")
		}
		if called {
			t.Fatalf("resolver must not be called for non-allowlisted DNS host")
		}
	})

	t.Run("allows_verified_ip_inside_allowed_cidrs_directly", func(t *testing.T) {
		dialFn := planner.NewSafeDialContext(
			&net.Dialer{},
			[]string{"127.0.0.0/8"},
			[]string{targetHost},
			func(_ context.Context, host string) ([]net.IPAddr, error) {
				if host != targetHost {
					t.Errorf("lookup host = %q, want %q", host, targetHost)
				}
				return []net.IPAddr{{IP: net.ParseIP("127.0.0.1")}}, nil
			},
		)
		conn, dialErr := dialFn(t.Context(), "tcp", targetAddr)
		if dialErr != nil {
			t.Fatalf("expected verified IP 127.0.0.1 inside 127.0.0.0/8 to dial cleanly: %v", dialErr)
		}
		_ = conn.Close()
	})

	_ = ln.Close()
	<-acceptDone
}
