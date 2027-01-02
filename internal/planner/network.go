// SPDX-License-Identifier: Apache-2.0

package planner

import (
	"context"
	"fmt"
	"net"
	"net/netip"
	"net/url"
	"strconv"
	"strings"
	"time"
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
	ipv4ThisNetworkPrefix = netip.MustParsePrefix("0.0.0.0/8")
)

// LookupIPAddrFunc matches (*net.Resolver).LookupIPAddr for deterministic DNS testing.
type LookupIPAddrFunc func(ctx context.Context, host string) ([]net.IPAddr, error)

func isUnspecifiedOrThisNetworkIP(addr netip.Addr) bool {
	ip := addr.WithZone("").Unmap()
	if !ip.IsValid() {
		return true
	}
	return ip.IsUnspecified() || ipv4ThisNetworkPrefix.Contains(ip)
}

// ValidateEgressDomain validates an opt-in network.allowed_egress_domains entry.
// Entries must be strict lowercase FQDN hostnames with at least two labels, no scheme,
// no path, no port, no wildcard '*', no whitespace, no IP literal, and not localhost.
func ValidateEgressDomain(domain string) error {
	if domain == "" {
		return fmt.Errorf("egress domain must not be empty")
	}
	if strings.TrimSpace(domain) != domain {
		return fmt.Errorf("egress domain %q must not contain leading or trailing whitespace", domain)
	}
	if len(domain) > 253 {
		return fmt.Errorf("egress domain %q exceeds 253 characters", domain)
	}
	if strings.ToLower(domain) != domain {
		return fmt.Errorf("egress domain %q must be strictly lowercase", domain)
	}
	if strings.ContainsAny(domain, ":/?#*\\@ \t\r\n") {
		return fmt.Errorf("egress domain %q contains forbidden character (scheme, port, path, wildcard, or whitespace)", domain)
	}
	for i := 0; i < len(domain); i++ {
		if domain[i] < 0x20 || domain[i] == 0x7f {
			return fmt.Errorf("egress domain %q contains forbidden control character 0x%02x", domain, domain[i])
		}
	}
	if domain == "localhost" || strings.HasSuffix(domain, ".localhost") {
		return fmt.Errorf("egress domain %q must not be localhost", domain)
	}
	if _, err := netip.ParseAddr(domain); err == nil {
		return fmt.Errorf("egress domain %q must be a DNS FQDN, not an IP literal", domain)
	}
	if strings.HasPrefix(domain, ".") || strings.HasSuffix(domain, ".") {
		return fmt.Errorf("egress domain %q must not start or end with '.'", domain)
	}
	labels := strings.Split(domain, ".")
	if len(labels) < 2 {
		return fmt.Errorf("egress domain %q must be a fully qualified domain name with at least two labels", domain)
	}
	for _, label := range labels {
		if len(label) == 0 || len(label) > 63 {
			return fmt.Errorf("egress domain %q has invalid label %q (length must be 1..63)", domain, label)
		}
		if label[0] == '-' || label[len(label)-1] == '-' {
			return fmt.Errorf("egress domain %q label %q must not start or end with '-'", domain, label)
		}
		for i := 0; i < len(label); i++ {
			c := label[i]
			if (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '-' {
				return fmt.Errorf("egress domain %q label %q contains invalid character %q", domain, label, c)
			}
		}
	}
	// Reject numeric-only TLDs (including octal/hex IPv4 encodings like 0177.0.0.1).
	tld := labels[len(labels)-1]
	hasAlpha := false
	for i := 0; i < len(tld); i++ {
		if tld[i] >= 'a' && tld[i] <= 'z' {
			hasAlpha = true
			break
		}
	}
	if !hasAlpha {
		return fmt.Errorf("egress domain %q TLD %q must contain at least one ASCII letter", domain, tld)
	}
	return nil
}

// IsIPInCIDRs reports whether addr (after Unmap) matches at least one prefix in cidrs.
func IsIPInCIDRs(addr netip.Addr, cidrs []string) (bool, error) {
	ip := addr.WithZone("").Unmap()
	if !ip.IsValid() {
		return false, fmt.Errorf("invalid ip address")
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

// IsEndpointAllowedStatic checks static MESH-GUARD-10 eligibility for endpointURL:
// literal IPs / localhost must not be metadata/link-local and must satisfy allowedCIDRs
// (when non-empty); non-literal DNS hostnames must use https:// and exact-match a valid
// entry in allowedEgressDomains.
func IsEndpointAllowedStatic(endpointURL string, allowedCIDRs, allowedEgressDomains []string) (bool, error) {
	u, err := url.Parse(strings.TrimSpace(endpointURL))
	if err != nil {
		return false, fmt.Errorf("invalid endpoint URL %q: %w", endpointURL, err)
	}
	host := u.Hostname()
	if host == "" {
		return false, fmt.Errorf("endpoint URL %q has empty host", endpointURL)
	}

	if strings.EqualFold(host, "localhost") {
		ip := netip.MustParseAddr("127.0.0.1")
		if len(allowedCIDRs) == 0 {
			return true, nil
		}
		return IsIPInCIDRs(ip, allowedCIDRs)
	}
	if addr, parseErr := netip.ParseAddr(host); parseErr == nil {
		ip := addr.WithZone("").Unmap()
		if IsBlockedMetadataOrLinkLocalIP(ip) {
			return false, fmt.Errorf("endpoint %q targets blocked cloud metadata or link-local IP %s", endpointURL, ip)
		}
		if len(allowedCIDRs) == 0 {
			return true, nil
		}
		return IsIPInCIDRs(ip, allowedCIDRs)
	}

	// Non-literal DNS hostname: fail-closed unless explicitly allowlisted over https://.
	if len(allowedEgressDomains) == 0 {
		return false, fmt.Errorf("endpoint host %q is not a literal IP and network.allowed_egress_domains is empty", host)
	}
	matched := false
	for _, d := range allowedEgressDomains {
		if ValidateEgressDomain(d) == nil && d == host {
			matched = true
			break
		}
	}
	if !matched {
		return false, fmt.Errorf("endpoint host %q is not exact-matched in network.allowed_egress_domains", host)
	}
	if u.Scheme != "https" {
		return false, fmt.Errorf("endpoint %q uses scheme %q for egress domain %q (https required)", endpointURL, u.Scheme, host)
	}
	return true, nil
}

// NewSafeDialContext wraps baseDialer.DialContext with fail-closed SSRF and DNS-rebinding
// protection. Resolved IPs are verified unconditionally against cloud metadata / link-local /
// unspecified ranges (169.254.0.0/16, fe80::/10, fd00:ec2::254, 100.100.100.200, 0.0.0.0/8, ::)
// and against allowedCIDRs (when non-empty), then dialed directly by verified literal IP so
// there is zero TOCTOU DNS rebinding while http.Transport preserves original TLS SNI.
func NewSafeDialContext(
	baseDialer *net.Dialer,
	allowedCIDRs []string,
	allowedEgressDomains []string,
	lookupFn LookupIPAddrFunc,
) func(ctx context.Context, network, addr string) (net.Conn, error) {
	if baseDialer == nil {
		baseDialer = &net.Dialer{
			Timeout:   5 * time.Second,
			KeepAlive: 30 * time.Second,
		}
	}
	if lookupFn == nil {
		lookupFn = net.DefaultResolver.LookupIPAddr
	}

	prefixes := make([]netip.Prefix, 0, len(allowedCIDRs))
	var cidrParseErr error
	for _, rawCIDR := range allowedCIDRs {
		pfx, err := parseNormalizedPrefix(rawCIDR)
		if err != nil {
			cidrParseErr = err
			break
		}
		prefixes = append(prefixes, pfx)
	}

	egressSet := make(map[string]bool, len(allowedEgressDomains))
	for _, domain := range allowedEgressDomains {
		if ValidateEgressDomain(domain) == nil {
			egressSet[domain] = true
		}
	}

	return func(ctx context.Context, network, addr string) (net.Conn, error) {
		if cidrParseErr != nil {
			return nil, fmt.Errorf("safe dialer invalid allowed_cidrs: %w", cidrParseErr)
		}
		host, port, err := net.SplitHostPort(addr)
		if err != nil {
			return nil, fmt.Errorf("safe dialer invalid dial target %q: %w", addr, err)
		}

		if strings.EqualFold(host, "localhost") {
			ip := netip.MustParseAddr("127.0.0.1")
			if len(prefixes) > 0 && !prefixesContainIP(prefixes, ip) {
				return nil, fmt.Errorf("safe dialer blocked loopback %s outside network.allowed_cidrs", ip)
			}
			return baseDialer.DialContext(ctx, network, net.JoinHostPort(ip.String(), port))
		}

		if parsedIP, parseErr := netip.ParseAddr(host); parseErr == nil {
			ip := parsedIP.WithZone("").Unmap()
			if IsBlockedMetadataOrLinkLocalIP(ip) || isUnspecifiedOrThisNetworkIP(ip) {
				return nil, fmt.Errorf("safe dialer blocked forbidden IP %s", ip)
			}
			if len(prefixes) > 0 && !prefixesContainIP(prefixes, ip) {
				return nil, fmt.Errorf("safe dialer blocked IP %s outside network.allowed_cidrs", ip)
			}
			return baseDialer.DialContext(ctx, network, net.JoinHostPort(ip.String(), port))
		}

		// Non-literal DNS hostname: must exact-match validated allowed_egress_domains.
		if len(egressSet) == 0 || !egressSet[host] {
			return nil, fmt.Errorf("safe dialer blocked DNS host %q: not exact-matched in network.allowed_egress_domains", host)
		}

		resolved, lookupErr := lookupFn(ctx, host)
		if lookupErr != nil {
			return nil, fmt.Errorf("safe dialer resolve %q: %w", host, lookupErr)
		}
		if len(resolved) == 0 {
			return nil, fmt.Errorf("safe dialer resolve %q: no IP addresses returned", host)
		}

		var verifiedIPs []netip.Addr
		var outsideCIDRs []string
		for _, ipAddr := range resolved {
			parsed, ok := netip.AddrFromSlice(ipAddr.IP)
			if !ok {
				continue
			}
			ip := parsed.WithZone("").Unmap()
			if IsBlockedMetadataOrLinkLocalIP(ip) || isUnspecifiedOrThisNetworkIP(ip) {
				return nil, fmt.Errorf("safe dialer DNS-rebinding blocked: %q resolved to forbidden metadata/link-local/unspecified IP %s", host, ip)
			}
			if len(prefixes) > 0 && !prefixesContainIP(prefixes, ip) {
				outsideCIDRs = append(outsideCIDRs, ip.String())
				continue
			}
			verifiedIPs = append(verifiedIPs, ip)
		}

		if len(verifiedIPs) == 0 {
			return nil, fmt.Errorf("safe dialer DNS-rebinding blocked: %q resolved IP(s) %v outside network.allowed_cidrs", host, outsideCIDRs)
		}

		var lastErr error
		for _, verifiedIP := range verifiedIPs {
			conn, dialErr := baseDialer.DialContext(ctx, network, net.JoinHostPort(verifiedIP.String(), port))
			if dialErr == nil {
				return conn, nil
			}
			lastErr = dialErr
		}
		return nil, lastErr
	}
}

func prefixesContainIP(prefixes []netip.Prefix, ip netip.Addr) bool {
	for _, pfx := range prefixes {
		if pfx.Contains(ip) {
			return true
		}
	}
	return false
}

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
	if addr, parseErr := netip.ParseAddr(host); parseErr == nil {
		ip := addr.WithZone("").Unmap()
		return IsBlockedMetadataOrLinkLocalIP(ip), ip, nil
	}
	// Non-literal hostnames are checked separately by AllowedCIDRs / endpoint validation.
	return false, netip.Addr{}, nil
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
