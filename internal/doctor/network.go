// SPDX-License-Identifier: Apache-2.0

package doctor

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"sort"
	"strings"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

const defaultTailnetCIDR = "100.64.0.0/10"

type localNetworkSnapshot struct {
	TailscaleIPs []string
	PrivateIPs   []string
	LoopbackIPs  []string
}

type probeResult struct {
	StatusCode      int
	BodyBytes       int
	Body            []byte
	BodyExceeded    bool
	RedirectBlocked bool
	Location        string
	Err             error
}

func inspectLocalInterfaces() (localNetworkSnapshot, error) {
	ifaces, err := net.Interfaces()
	if err != nil {
		return localNetworkSnapshot{}, fmt.Errorf("enumerate local network interfaces: %w", err)
	}

	tailscaleSet := make(map[string]struct{})
	privateSet := make(map[string]struct{})
	loopbackSet := make(map[string]struct{})

	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 {
			continue
		}
		addrs, addrErr := iface.Addrs()
		if addrErr != nil {
			continue
		}
		for _, a := range addrs {
			var rawIP net.IP
			switch v := a.(type) {
			case *net.IPNet:
				rawIP = v.IP
			case *net.IPAddr:
				rawIP = v.IP
			default:
				continue
			}
			parsed, ok := netip.AddrFromSlice(rawIP)
			if !ok {
				continue
			}
			ip := parsed.WithZone("").Unmap()
			switch planner.ClassifyIP(ip) {
			case planner.AddrClassTailscaleCGNAT, planner.AddrClassTailscaleULA:
				tailscaleSet[ip.String()] = struct{}{}
			case planner.AddrClassRFC1918, planner.AddrClassPrivateULA:
				privateSet[ip.String()] = struct{}{}
			case planner.AddrClassLoopback:
				loopbackSet[ip.String()] = struct{}{}
			}
		}
	}

	return localNetworkSnapshot{
		TailscaleIPs: sortedMapKeys(tailscaleSet),
		PrivateIPs:   sortedMapKeys(privateSet),
		LoopbackIPs:  sortedMapKeys(loopbackSet),
	}, nil
}

func sortedMapKeys(m map[string]struct{}) []string {
	if len(m) == 0 {
		return nil
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func check02BindSecurity(cfg *planner.MeshConfig, mockProfile MockProfile, allowPublicFlag bool) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDBindSecurity,
		Name:    "Data-Plane & Admin-Plane Bind Security",
	}

	if mockProfile == MockPublicBindViolation {
		check.Status = StatusFail
		check.Detail = "mock profile public_bind_violation: data plane configured on 0.0.0.0:8080 (wildcard_public) without double-lock (require_private_bind=false, allow_public_bind=true, --allow-public-bind)"
		check.Remediation = "Bind listen_data_plane to a private Tailnet, RFC1918, or loopback IP (e.g. 100.64.0.10:8080 or 127.0.0.1:8080), or explicitly satisfy the public-bind double-lock"
		return check
	}

	if cfg == nil {
		check.Status = StatusPass
		if mockProfile != MockNone {
			check.Detail = "no mesh.yaml supplied; simulated host defaults enforce isolated private loopback binds (127.0.0.1:8080, 127.0.0.1:9090)"
		} else {
			check.Detail = "no mesh.yaml supplied; default listen sockets are isolated on loopback (127.0.0.1:8080, 127.0.0.1:9090)"
		}
		return check
	}

	var failReasons []string
	var warnReasons []string

	dataClass, dataErr := planner.ClassifyListenAddr(cfg.Network.ListenDataPlane)
	if dataErr != nil {
		failReasons = append(failReasons, fmt.Sprintf("invalid listen_data_plane: %v", dataErr))
	}

	adminClass, adminErr := planner.ClassifyListenAddr(cfg.Network.ListenAdmin)
	if adminErr != nil {
		failReasons = append(failReasons, fmt.Sprintf("invalid listen_admin: %v", adminErr))
	}

	if dataErr == nil && adminErr == nil {
		if dataClass.IP == adminClass.IP && dataClass.Port == adminClass.Port {
			failReasons = append(failReasons, fmt.Sprintf(
				"listen_data_plane and listen_admin share identical socket %s:%d (admin plane must remain isolated)",
				dataClass.Host, dataClass.Port,
			))
		}
	}

	privateRequired := planner.IsPrivateBindRequired(cfg)

	if dataErr == nil {
		switch dataClass.Class {
		case planner.AddrClassLinkLocal:
			failReasons = append(failReasons, fmt.Sprintf(
				"unsafe link-local data-plane bind %q (normalized %s, class %s) is unconditionally blocked",
				cfg.Network.ListenDataPlane, dataClass.Host, dataClass.Class,
			))
		case planner.AddrClassWildcardPublic, planner.AddrClassPublicRoutable:
			doubleLocked := !privateRequired && cfg.Network.AllowPublicBind && allowPublicFlag
			if !doubleLocked {
				failReasons = append(failReasons, fmt.Sprintf(
					"public/wildcard data-plane bind %q (normalized %s, class %s) rejected without full double-lock (require_private_bind=false, allow_public_bind=true, --allow-public-bind)",
					cfg.Network.ListenDataPlane, dataClass.Host, dataClass.Class,
				))
			} else {
				warnReasons = append(warnReasons, fmt.Sprintf(
					"public/wildcard data-plane bind %q (%s) explicitly unlocked via double-lock",
					cfg.Network.ListenDataPlane, dataClass.Class,
				))
			}
		}
	}

	if adminErr == nil {
		switch adminClass.Class {
		case planner.AddrClassLoopback:
			// Loopback admin socket is always allowed.
		case planner.AddrClassLinkLocal:
			failReasons = append(failReasons, fmt.Sprintf(
				"unsafe link-local admin bind %q (normalized %s) is unconditionally blocked",
				cfg.Network.ListenAdmin, adminClass.Host,
			))
		case planner.AddrClassTailscaleCGNAT, planner.AddrClassTailscaleULA:
			if !cfg.Network.AllowPrivateAdmin {
				failReasons = append(failReasons, fmt.Sprintf(
					"Tailnet admin bind %q (%s) requires network.allow_private_admin: true",
					cfg.Network.ListenAdmin, adminClass.Class,
				))
			}
		case planner.AddrClassRFC1918, planner.AddrClassPrivateULA:
			if !cfg.Network.AllowPrivateAdmin {
				failReasons = append(failReasons, fmt.Sprintf(
					"non-loopback private admin bind %q (%s) requires network.allow_private_admin: true",
					cfg.Network.ListenAdmin, adminClass.Class,
				))
			} else {
				warnReasons = append(warnReasons, fmt.Sprintf(
					"admin plane bound to non-loopback LAN socket %q (%s); prefer loopback (127.0.0.1) or Tailnet",
					cfg.Network.ListenAdmin, adminClass.Class,
				))
			}
		case planner.AddrClassWildcardPublic, planner.AddrClassPublicRoutable:
			adminDoubleLocked := !privateRequired && cfg.Network.AllowPublicBind && cfg.Network.AllowPublicAdmin && allowPublicFlag
			if !adminDoubleLocked {
				failReasons = append(failReasons, fmt.Sprintf(
					"public/wildcard admin bind %q (normalized %s, class %s) blocked; keep admin on loopback or Tailnet",
					cfg.Network.ListenAdmin, adminClass.Host, adminClass.Class,
				))
			} else {
				warnReasons = append(warnReasons, fmt.Sprintf(
					"public/wildcard admin bind %q (%s) explicitly unlocked; restrict to loopback",
					cfg.Network.ListenAdmin, adminClass.Class,
				))
			}
		}

		// Fail-closed admin authentication guard whenever admin is non-loopback or elevated.
		if adminClass.Class != planner.AddrClassLoopback || cfg.Network.AllowPrivateAdmin || cfg.Network.AllowPublicAdmin {
			hasAdminAuth := cfg.Network.Auth != nil &&
				(strings.TrimSpace(cfg.Network.Auth.AdminAPIKeyEnv) != "" || strings.TrimSpace(cfg.Network.Auth.AdminBearerEnv) != "")
			if !hasAdminAuth {
				failReasons = append(failReasons, fmt.Sprintf(
					"non-loopback or elevated admin bind %q requires network.auth.admin_api_key_env or admin_bearer_env",
					cfg.Network.ListenAdmin,
				))
			}
		}
	}

	if len(failReasons) > 0 {
		check.Status = StatusFail
		check.Detail = strings.Join(failReasons, "; ")
		check.Remediation = "Bind listen_data_plane to a private/Tailnet/loopback IP and isolate listen_admin on 127.0.0.1:9090 (or satisfy the explicit double-lock)"
		return check
	}
	if len(warnReasons) > 0 {
		check.Status = StatusWarn
		check.Detail = strings.Join(warnReasons, "; ")
		check.Remediation = "Prefer private Tailscale/RFC1918 data-plane binds and loopback-only admin sockets"
		return check
	}

	check.Status = StatusPass
	check.Detail = fmt.Sprintf(
		"data plane %s (%s) and admin plane %s (%s) are isolated on compliant private/loopback sockets",
		dataClass.Raw, dataClass.Class, adminClass.Raw, adminClass.Class,
	)
	return check
}

func check03NetworkPosture(cfg *planner.MeshConfig, mockProfile MockProfile) DoctorCheck {
	check := DoctorCheck{
		CheckID: CheckIDNetworkPost,
		Name:    "Tailscale / Private Network Posture",
	}

	if mockProfile == MockTailscaleDown {
		check.Status = StatusFail
		check.Detail = "mock profile tailscale_down: local Tailnet interface (100.64.0.0/10) is offline/unreachable; worker overlay routes unavailable"
		check.Remediation = "Start tailscaled, authenticate with 'tailscale up', and confirm a 100.64.0.0/10 interface is active"
		return check
	}

	// Static config posture checks run in both mock and live modes whenever cfg is supplied.
	var configIssues []string
	if cfg != nil {
		tailnetCIDR := defaultTailnetCIDR
		if cfg.Network.Tailscale != nil && strings.TrimSpace(cfg.Network.Tailscale.TailnetCIDR) != "" {
			tailnetCIDR = cfg.Network.Tailscale.TailnetCIDR
		}

		if cfg.Network.Mode == planner.NetworkTailscale {
			if cfg.Network.Tailscale == nil {
				configIssues = append(configIssues, "network.mode=tailscale requires network.tailscale configuration")
			}
			for _, node := range cfg.Nodes {
				inCGNAT, cgnatErr := planner.IsIPInCIDR(node.TailscaleIP, defaultTailnetCIDR)
				inConfigured, cfgErr := planner.IsIPInCIDR(node.TailscaleIP, tailnetCIDR)
				if cgnatErr != nil || !inCGNAT || cfgErr != nil || !inConfigured {
					configIssues = append(configIssues, fmt.Sprintf(
						"node %q tailscale_ip %q must reside within %s (Tailnet CGNAT %s)",
						node.NodeID, node.TailscaleIP, tailnetCIDR, defaultTailnetCIDR,
					))
				}
			}
		} else if cfg.Network.Mode == planner.NetworkLoopbackMock {
			for _, node := range cfg.Nodes {
				rawIP := strings.TrimSpace(node.TailscaleIP)
				if rawIP == "" {
					continue
				}
				parsedIP, parseErr := netip.ParseAddr(rawIP)
				isLoopback := parseErr == nil && planner.ClassifyIP(parsedIP.WithZone("").Unmap()) == planner.AddrClassLoopback
				inCGNAT, cgnatErr := planner.IsIPInCIDR(rawIP, defaultTailnetCIDR)
				if !isLoopback && (cgnatErr != nil || !inCGNAT) {
					configIssues = append(configIssues, fmt.Sprintf(
						"node %q tailscale_ip %q must be loopback (127.0.0.1 / ::1) or Tailnet CGNAT %s in loopback_mock mode",
						node.NodeID, node.TailscaleIP, defaultTailnetCIDR,
					))
				}
			}
		} else {
			for _, node := range cfg.Nodes {
				if strings.TrimSpace(node.TailscaleIP) == "" {
					continue
				}
				inCGNAT, cgnatErr := planner.IsIPInCIDR(node.TailscaleIP, defaultTailnetCIDR)
				if cgnatErr != nil || !inCGNAT {
					configIssues = append(configIssues, fmt.Sprintf(
						"node %q tailscale_ip %q is outside Tailnet CGNAT %s",
						node.NodeID, node.TailscaleIP, defaultTailnetCIDR,
					))
				}
			}
		}

		for _, pool := range cfg.Pools {
			for _, sl := range pool.Slices {
				inAllowed, epErr := planner.IsEndpointAllowedStatic(
					sl.Endpoint,
					cfg.Network.AllowedCIDRs,
					cfg.Network.AllowedEgressDomains,
				)
				if epErr != nil || !inAllowed {
					configIssues = append(configIssues, fmt.Sprintf(
						"slice %q endpoint %q violates network.allowed_cidrs / network.allowed_egress_domains policy",
						sl.SliceID, sl.Endpoint,
					))
				}
			}
		}
	}

	if len(configIssues) > 0 {
		check.Status = StatusFail
		check.Detail = strings.Join(configIssues, "; ")
		check.Remediation = "Assign node tailscale_ip values inside 100.64.0.0/10 and keep all slice endpoints within network.allowed_cidrs"
		return check
	}

	if mockProfile != MockNone {
		check.Status = StatusPass
		nodeCount := 0
		if cfg != nil {
			nodeCount = len(cfg.Nodes)
		}
		switch mockProfile {
		case MockMixed3VendorHealthy:
			check.Detail = fmt.Sprintf(
				"mock profile %s: Tailnet CGNAT (100.64.0.0/10) overlay healthy across multi-vendor mesh (%d configured node(s), all endpoints within allowed_cidrs)",
				mockProfile, nodeCount,
			)
		default:
			check.Detail = fmt.Sprintf(
				"mock profile %s: Tailnet CGNAT (100.64.0.0/10) overlay reachable (%d configured node(s), all endpoints within allowed_cidrs)",
				mockProfile, nodeCount,
			)
		}
		return check
	}

	// Live host interface inspection.
	snap, err := inspectLocalInterfaces()
	if err != nil {
		check.Status = StatusWarn
		check.Detail = fmt.Sprintf("unable to inspect local network interfaces: %v", err)
		check.Remediation = "Verify local network interface visibility and Tailnet/private routing table"
		return check
	}

	if cfg == nil {
		check.Status = StatusPass
		check.Detail = fmt.Sprintf(
			"local interfaces enumerated (tailscale=%d, private=%d, loopback=%d)",
			len(snap.TailscaleIPs), len(snap.PrivateIPs), len(snap.LoopbackIPs),
		)
		return check
	}

	switch cfg.Network.Mode {
	case planner.NetworkTailscale:
		if len(snap.TailscaleIPs) == 0 {
			check.Status = StatusFail
			check.Detail = "network.mode=tailscale configured, but no active local Tailnet interface (100.64.0.0/10 or fd7a:115c:a1e0::/48) was detected"
			check.Remediation = "Start tailscaled and bring up the host Tailnet interface before launching magic-box-mesh"
			return check
		}
		check.Status = StatusPass
		check.Detail = fmt.Sprintf(
			"active Tailnet interface detected (%s); all %d node tailscale_ip and slice endpoints match allowed_cidrs",
			strings.Join(snap.TailscaleIPs, ", "), len(cfg.Nodes),
		)
		return check

	case planner.NetworkLoopbackMock:
		if len(snap.LoopbackIPs) == 0 {
			check.Status = StatusFail
			check.Detail = "network.mode=loopback_mock configured, but no active loopback interface was detected"
			check.Remediation = "Ensure host loopback interface (lo / lo0) is up"
			return check
		}
		check.Status = StatusPass
		check.Detail = fmt.Sprintf(
			"loopback_mock mode verified with active loopback interface (%s) and compliant allowed_cidrs",
			strings.Join(snap.LoopbackIPs, ", "),
		)
		return check

	default:
		if len(snap.PrivateIPs) == 0 && len(snap.TailscaleIPs) == 0 {
			check.Status = StatusWarn
			check.Detail = fmt.Sprintf(
				"network.mode=%s configured, but no active RFC1918/private/Tailnet host IP was detected (loopback=%d)",
				cfg.Network.Mode, len(snap.LoopbackIPs),
			)
			check.Remediation = "Verify private LAN or WireGuard interface connectivity to accelerator hosts"
			return check
		}
		check.Status = StatusPass
		check.Detail = fmt.Sprintf(
			"network.mode=%s private posture verified (private=%d, tailscale=%d); all slice endpoints within allowed_cidrs",
			cfg.Network.Mode, len(snap.PrivateIPs), len(snap.TailscaleIPs),
		)
		return check
	}
}

func newSafeProbeClient(opts Options) (*http.Client, func()) {
	timeout := opts.ProbeTimeout
	if timeout <= 0 {
		timeout = defaultProbeTimeout
	}

	noRedirect := func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}

	if opts.HTTPClient != nil {
		// Shallow-copy caller client to avoid mutating caller state while strictly
		// enforcing zero redirect following (TRAP-08) and bounded probe timeout.
		cloned := *opts.HTTPClient
		if cloned.Timeout <= 0 || opts.ProbeTimeout > 0 {
			cloned.Timeout = timeout
		}
		cloned.CheckRedirect = noRedirect
		return &cloned, func() {}
	}

	dialer := &net.Dialer{
		Timeout:   timeout,
		KeepAlive: 15 * time.Second,
	}
	tr := &http.Transport{
		Proxy:                 nil,
		DialContext:           dialer.DialContext,
		MaxIdleConns:          16,
		MaxIdleConnsPerHost:   4,
		IdleConnTimeout:       15 * time.Second,
		ResponseHeaderTimeout: timeout,
		DisableCompression:    true,
	}
	client := &http.Client{
		Transport:     tr,
		Timeout:       timeout,
		CheckRedirect: noRedirect,
	}
	return client, func() {
		tr.CloseIdleConnections()
	}
}

func joinEndpointPath(baseEndpoint, relPath string) (string, error) {
	u, err := url.Parse(strings.TrimSpace(baseEndpoint))
	if err != nil {
		return "", fmt.Errorf("invalid endpoint URL %q: %w", baseEndpoint, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("unsupported endpoint scheme %q (must be http or https)", u.Scheme)
	}
	if u.Hostname() == "" {
		return "", fmt.Errorf("endpoint URL %q has an empty host", baseEndpoint)
	}
	if u.User != nil {
		return "", fmt.Errorf("endpoint URL %q contains forbidden embedded credentials", baseEndpoint)
	}

	cleanRel := strings.TrimSpace(relPath)
	if cleanRel == "" {
		cleanRel = "/"
	}
	relURL, err := url.Parse(cleanRel)
	if err != nil {
		return "", fmt.Errorf("invalid probe path %q: %w", relPath, err)
	}
	if relURL.Scheme != "" || relURL.Host != "" {
		return "", fmt.Errorf("probe path %q must be relative, not an absolute URL", relPath)
	}

	basePath := strings.TrimRight(u.Path, "/")
	subPath := "/" + strings.TrimLeft(relURL.Path, "/")
	u.Path = basePath + subPath
	u.RawPath = ""
	u.RawQuery = relURL.RawQuery
	u.Fragment = ""
	return u.String(), nil
}

func probeEndpoint(ctx context.Context, client *http.Client, targetURL, bearerToken string, maxBodyBytes int64) probeResult {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return probeResult{Err: err}
	}
	req.Header.Set("User-Agent", "magic-box-mesh-doctor")
	if bearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+bearerToken)
	}

	resp, err := client.Do(req) //nolint:gosec // Endpoint URL is operator-configured, validated http/https, with redirects blocked.
	if err != nil {
		return probeResult{Err: err}
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	if resp.StatusCode >= 300 && resp.StatusCode <= 399 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return probeResult{
			StatusCode:      resp.StatusCode,
			RedirectBlocked: true,
			Location:        resp.Header.Get("Location"),
		}
	}

	if maxBodyBytes <= 0 {
		maxBodyBytes = maxHealthProbeBytes
	}
	limited := io.LimitReader(resp.Body, maxBodyBytes+1)
	body, readErr := io.ReadAll(limited)
	if readErr != nil {
		return probeResult{
			StatusCode: resp.StatusCode,
			Err:        readErr,
		}
	}
	if int64(len(body)) > maxBodyBytes {
		return probeResult{
			StatusCode:   resp.StatusCode,
			BodyBytes:    len(body),
			BodyExceeded: true,
		}
	}

	return probeResult{
		StatusCode: resp.StatusCode,
		BodyBytes:  len(body),
		Body:       body,
	}
}
