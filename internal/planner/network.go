// SPDX-License-Identifier: Apache-2.0

package planner

import (
	"fmt"
	"net"
	"net/netip"
	"net/url"
	"strconv"
	"strings"
)

var (
	tailscaleCGNATPrefix = netip.MustParsePrefix("100.64.0.0/10")
	tailscaleULAPrefix   = netip.MustParsePrefix("fd7a:115c:a1e0::/48")
	privateULAPrefix     = netip.MustParsePrefix("fc00::/7")
	rfc1918Prefixes      = []netip.Prefix{
		netip.MustParsePrefix("10.0.0.0/8"),
		netip.MustParsePrefix("172.16.0.0/12"),
		netip.MustParsePrefix("192.168.0.0/16"),
	}
	ipv4LinkLocalPrefix   = netip.MustParsePrefix("169.254.0.0/16")
	ipv6LinkLocalPrefix   = netip.MustParsePrefix("fe80::/10")
	awsIMDSv6Prefix       = netip.MustParsePrefix("fd00:ec2::254/128")
	alibabaMetadataPrefix = netip.MustParsePrefix("100.100.100.200/32")
)

// IsBlockedMetadataOrLinkLocalIP reports whether addr (after Unmap) belongs to a cloud
// instance metadata service or link-local range that must never be targeted by the mesh.
func IsBlockedMetadataOrLinkLocalIP(addr netip.Addr) bool {
	ip := addr.WithZone("").Unmap()
	if !ip.IsValid() {
		return false
	}
	return ipv4LinkLocalPrefix.Contains(ip) ||
		ipv6LinkLocalPrefix.Contains(ip) ||
		awsIMDSv6Prefix.Contains(ip) ||
		alibabaMetadataPrefix.Contains(ip) ||
		ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast()
}

// IsEndpointMetadataOrLinkLocal reports whether endpointURL targets a blocked cloud
// metadata or link-local IP (169.254.0.0/16, fe80::/10, fd00:ec2::254, 100.100.100.200).
func IsEndpointMetadataOrLinkLocal(endpointURL string) (bool, netip.Addr, error) {
	u, err := url.Parse(strings.TrimSpace(endpointURL))
	if err != nil {
		return false, netip.Addr{}, fmt.Errorf("invalid endpoint URL %q: %w", endpointURL, err)
	}
	host := u.Hostname()
	if host == "" {
		return false, netip.Addr{}, fmt.Errorf("endpoint URL %q has empty host", endpointURL)
	}
	if strings.EqualFold(host, "localhost") {
		return false, netip.MustParseAddr("127.0.0.1"), nil
	}
	addr, parseErr := netip.ParseAddr(host)
	if parseErr != nil {
		// Non-literal hostnames are checked separately by AllowedCIDRs / endpoint validation.
		return false, netip.Addr{}, nil
	}
	ip := addr.WithZone("").Unmap()
	return IsBlockedMetadataOrLinkLocalIP(ip), ip, nil
}

// ValidateProbePath verifies that a health or metrics path starts with '/' and contains
// no path traversal (".."), query ('?'), fragment ('#'), userinfo ('@'), whitespace, or
// ASCII control characters.
func ValidateProbePath(rawPath string) error {
	if rawPath == "" {
		return fmt.Errorf("probe path must not be empty")
	}
	if !strings.HasPrefix(rawPath, "/") {
		return fmt.Errorf("probe path %q must start with '/'", rawPath)
	}
	if strings.Contains(rawPath, "..") {
		return fmt.Errorf("probe path %q must not contain '..' path traversal", rawPath)
	}
	if strings.ContainsAny(rawPath, "?#@ \t\r\n") {
		return fmt.Errorf("probe path %q contains forbidden character (?, #, @, or whitespace)", rawPath)
	}
	for i := 0; i < len(rawPath); i++ {
		if rawPath[i] < 0x20 || rawPath[i] == 0x7f {
			return fmt.Errorf("probe path %q contains forbidden control character 0x%02x", rawPath, rawPath[i])
		}
	}
	return nil
}

// ClassifyIP classifies a normalized netip.Addr (after Unmap) into an AddrClass.
func ClassifyIP(addr netip.Addr) AddrClass {
	ip := addr.WithZone("").Unmap()
	if !ip.IsValid() {
		return AddrClassPublicRoutable
	}
	if ip.IsUnspecified() {
		return AddrClassWildcardPublic
	}
	if ip.IsLoopback() {
		return AddrClassLoopback
	}
	if IsBlockedMetadataOrLinkLocalIP(ip) {
		return AddrClassLinkLocal
	}
	if tailscaleCGNATPrefix.Contains(ip) {
		return AddrClassTailscaleCGNAT
	}
	if tailscaleULAPrefix.Contains(ip) {
		return AddrClassTailscaleULA
	}
	for _, pfx := range rfc1918Prefixes {
		if pfx.Contains(ip) {
			return AddrClassRFC1918
		}
	}
	if privateULAPrefix.Contains(ip) {
		return AddrClassPrivateULA
	}
	return AddrClassPublicRoutable
}

// ClassifyListenAddr parses and classifies a host:port listen address.
// It rejects non-IP hostnames (except "localhost", explicitly normalized to 127.0.0.1),
// unmaps IPv4-mapped IPv6 addresses (preventing [::ffff:0.0.0.0] bypasses), and detects
// empty hosts, wildcard binds, link-local (IMDS), and public routable addresses.
func ClassifyListenAddr(listenAddr string) (AddrClassification, error) {
	trimmed := strings.TrimSpace(listenAddr)
	if trimmed == "" {
		return AddrClassification{}, fmt.Errorf("listen address is empty")
	}

	host, portStr, err := net.SplitHostPort(trimmed)
	if err != nil {
		return AddrClassification{}, fmt.Errorf("invalid listen address %q: %w", listenAddr, err)
	}

	port, err := strconv.Atoi(portStr)
	if err != nil || port < 1 || port > 65535 {
		return AddrClassification{}, fmt.Errorf("invalid listen port %q in %q: must be 1..65535", portStr, listenAddr)
	}

	// Empty host (e.g. ":8080") binds all interfaces identically to 0.0.0.0 / ::.
	if host == "" {
		return AddrClassification{
			Raw:   trimmed,
			Host:  "",
			Port:  port,
			IP:    netip.IPv4Unspecified(),
			Class: AddrClassWildcardPublic,
		}, nil
	}

	if strings.EqualFold(host, "localhost") {
		loopback := netip.MustParseAddr("127.0.0.1")
		return AddrClassification{
			Raw:   trimmed,
			Host:  "127.0.0.1",
			Port:  port,
			IP:    loopback,
			Class: AddrClassLoopback,
		}, nil
	}

	addr, err := netip.ParseAddr(host)
	if err != nil {
		return AddrClassification{}, fmt.Errorf("listen host %q in %q must be a literal IP or localhost: %w", host, listenAddr, err)
	}

	ip := addr.WithZone("").Unmap()
	return AddrClassification{
		Raw:   trimmed,
		Host:  ip.String(),
		Port:  port,
		IP:    ip,
		Class: ClassifyIP(ip),
	}, nil
}

// IsIPInCIDR reports whether rawIP (after Unmap) falls inside the given CIDR prefix.
func IsIPInCIDR(rawIP, cidr string) (bool, error) {
	ipStr := strings.TrimSpace(rawIP)
	if ipStr == "" {
		return false, fmt.Errorf("ip address is empty")
	}
	addr, err := netip.ParseAddr(ipStr)
	if err != nil {
		return false, fmt.Errorf("invalid ip address %q: %w", rawIP, err)
	}
	pfx, err := parseNormalizedPrefix(cidr)
	if err != nil {
		return false, err
	}
	ip := addr.WithZone("").Unmap()
	return pfx.Contains(ip), nil
}

// IsEndpointInCIDRs verifies that endpointURL uses a literal IP (or localhost) whose
// unmapped address falls within at least one CIDR in cidrs.
func IsEndpointInCIDRs(endpointURL string, cidrs []string) (bool, error) {
	u, err := url.Parse(strings.TrimSpace(endpointURL))
	if err != nil {
		return false, fmt.Errorf("invalid endpoint URL %q: %w", endpointURL, err)
	}
	host := u.Hostname()
	if host == "" {
		return false, fmt.Errorf("endpoint URL %q has empty host", endpointURL)
	}

	var ip netip.Addr
	if strings.EqualFold(host, "localhost") {
		ip = netip.MustParseAddr("127.0.0.1")
	} else {
		addr, parseErr := netip.ParseAddr(host)
		if parseErr != nil {
			return false, fmt.Errorf("endpoint host %q in %q must be a literal IP or localhost", host, endpointURL)
		}
		ip = addr.WithZone("").Unmap()
	}

	if len(cidrs) == 0 {
		return false, nil
	}
	for _, rawCIDR := range cidrs {
		pfx, pfxErr := parseNormalizedPrefix(rawCIDR)
		if pfxErr != nil {
			return false, pfxErr
		}
		if pfx.Contains(ip) {
			return true, nil
		}
	}
	return false, nil
}

func parseNormalizedPrefix(rawCIDR string) (netip.Prefix, error) {
	pfx, err := netip.ParsePrefix(strings.TrimSpace(rawCIDR))
	if err != nil {
		return netip.Prefix{}, fmt.Errorf("invalid CIDR %q: %w", rawCIDR, err)
	}
	addr := pfx.Addr()
	if addr.Is4In6() {
		unmapped := addr.Unmap()
		bits := pfx.Bits() - 96
		if bits < 0 {
			bits = 0
		}
		return netip.PrefixFrom(unmapped, bits).Masked(), nil
	}
	return pfx.Masked(), nil
}
