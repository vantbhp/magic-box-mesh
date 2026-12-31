// SPDX-License-Identifier: Apache-2.0

package emitter

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/url"
	"sort"
	"strconv"
	"strings"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

type tailscaleACLRule struct {
	Action string   `json:"action"`
	Src    []string `json:"src"`
	Dst    []string `json:"dst"`
}

type tailscaleSSHRule struct {
	Action string   `json:"action"`
	Src    []string `json:"src"`
	Dst    []string `json:"dst"`
	Users  []string `json:"users"`
}

type tailscaleACLPolicy struct {
	TagOwners map[string][]string `json:"tagOwners"`
	ACLs      []tailscaleACLRule  `json:"acls"`
	SSH       []tailscaleSSHRule  `json:"ssh,omitempty"`
}

func buildTailscaleArtifacts(cfg *planner.MeshConfig) ([]plannedArtifact, error) {
	routerTag := "tag:magic-box-mesh"
	workerTag := "tag:magic-box-worker"
	tailnetCIDR := "100.64.0.0/10"
	magicDNSSuffix := ""
	useTailscaleSSH := false

	if cfg.Network.Tailscale != nil {
		if t := strings.TrimSpace(cfg.Network.Tailscale.RouterACLTag); t != "" {
			routerTag = t
		}
		if t := strings.TrimSpace(cfg.Network.Tailscale.WorkerACLTag); t != "" {
			workerTag = t
		}
		if c := strings.TrimSpace(cfg.Network.Tailscale.TailnetCIDR); c != "" {
			tailnetCIDR = c
		}
		magicDNSSuffix = strings.TrimSpace(cfg.Network.Tailscale.MagicDNSSuffix)
		useTailscaleSSH = cfg.Network.Tailscale.UseTailscaleSSH
	}

	if !isSafeTailscaleTag(routerTag) {
		return nil, fmt.Errorf("emitter: invalid tailscale router_acl_tag %q", routerTag)
	}
	if !isSafeTailscaleTag(workerTag) {
		return nil, fmt.Errorf("emitter: invalid tailscale worker_acl_tag %q", workerTag)
	}

	ports, err := collectSortedSlicePorts(cfg)
	if err != nil {
		return nil, err
	}

	aclBytes, err := renderTailscaleACLJSON(cfg, routerTag, workerTag, ports, useTailscaleSSH)
	if err != nil {
		return nil, err
	}
	upScriptBytes := renderTailscaleUpScript(cfg, routerTag, workerTag, tailnetCIDR, magicDNSSuffix, useTailscaleSSH)

	return []plannedArtifact{
		{
			RelPath: "tailscale_acl_snippet.json",
			Kind:    "tailscale_acl",
			Mode:    0o644,
			Content: aclBytes,
		},
		{
			RelPath: "tailscale_up.sh",
			Kind:    "tailscale_up",
			Mode:    0o755,
			Content: upScriptBytes,
		},
	}, nil
}

func isSafeTailscaleTag(tag string) bool {
	if !strings.HasPrefix(tag, "tag:") || len(tag) <= len("tag:") {
		return false
	}
	return !strings.ContainsAny(tag, " \t\r\n;|&$`'\"\\*")
}

func collectSortedSlicePorts(cfg *planner.MeshConfig) ([]int, error) {
	portSet := make(map[int]struct{})
	for _, p := range cfg.Pools {
		for _, sl := range p.Slices {
			u, err := url.Parse(strings.TrimSpace(sl.Endpoint))
			if err != nil {
				return nil, fmt.Errorf("emitter: parse slice endpoint %q for %q: %w", sl.Endpoint, sl.SliceID, err)
			}
			var port int
			if rawPort := u.Port(); rawPort != "" {
				parsed, convErr := strconv.Atoi(rawPort)
				if convErr != nil || parsed < 1 || parsed > 65535 {
					return nil, fmt.Errorf("emitter: invalid slice endpoint port %q for %q", rawPort, sl.SliceID)
				}
				port = parsed
			} else if strings.EqualFold(u.Scheme, "https") {
				port = 443
			} else {
				port = 80
			}
			portSet[port] = struct{}{}
		}
	}

	ports := make([]int, 0, len(portSet))
	for port := range portSet {
		ports = append(ports, port)
	}
	sort.Ints(ports)
	return ports, nil
}

func renderTailscaleACLJSON(
	cfg *planner.MeshConfig,
	routerTag string,
	workerTag string,
	ports []int,
	useTailscaleSSH bool,
) ([]byte, error) {
	dstEntries := make([]string, 0, len(ports))
	for _, port := range ports {
		dstEntries = append(dstEntries, fmt.Sprintf("%s:%d", workerTag, port))
	}

	tagOwners := map[string][]string{
		routerTag: {"autogroup:admin"},
		workerTag: {"autogroup:admin"},
	}

	policy := tailscaleACLPolicy{
		TagOwners: tagOwners,
		ACLs: []tailscaleACLRule{
			{
				Action: "accept",
				Src:    []string{routerTag},
				Dst:    dstEntries,
			},
		},
	}

	if useTailscaleSSH {
		sshUser := "ubuntu"
		if cfg.Network.SSH != nil && strings.TrimSpace(cfg.Network.SSH.DefaultUser) != "" {
			sshUser = strings.TrimSpace(cfg.Network.SSH.DefaultUser)
		}
		policy.SSH = []tailscaleSSHRule{
			{
				Action: "check",
				Src:    []string{routerTag},
				Dst:    []string{workerTag},
				Users:  []string{sshUser},
			},
		}
	}

	encoded, err := json.MarshalIndent(policy, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("emitter: marshal tailscale_acl_snippet.json: %w", err)
	}
	return append(encoded, '\n'), nil
}

func renderTailscaleUpScript(
	cfg *planner.MeshConfig,
	routerTag string,
	workerTag string,
	tailnetCIDR string,
	magicDNSSuffix string,
	useTailscaleSSH bool,
) []byte {
	sortedNodes := make([]planner.NodeConfig, len(cfg.Nodes))
	copy(sortedNodes, cfg.Nodes)
	sort.Slice(sortedNodes, func(i, j int) bool {
		return sortedNodes[i].NodeID < sortedNodes[j].NodeID
	})

	acceptDNS := "false"
	if magicDNSSuffix != "" {
		acceptDNS = "true"
	}

	var b bytes.Buffer
	b.WriteString("#!/usr/bin/env bash\n")
	b.WriteString("# SPDX-License-Identifier: Apache-2.0\n")
	fmt.Fprintf(&b, "# Least-privilege Tailscale node enrollment script for mesh %q (cluster_id=%s)\n", cfg.Metadata.Name, cfg.Metadata.ClusterID)
	fmt.Fprintf(&b, "# Expected Tailnet CIDR: %s\n", tailnetCIDR)
	b.WriteString("# Store TS_AUTHKEY in a chmod 0600 env file (for example: chmod 0600 .env.mesh && source .env.mesh).\n")
	b.WriteString("# Usage:\n")
	b.WriteString("#   ./tailscale_up.sh router\n")
	b.WriteString("#   ./tailscale_up.sh worker <node_id>\n\n")
	b.WriteString("set -euo pipefail\n\n")

	b.WriteString("ROLE=\"${1:-router}\"\n")
	b.WriteString("NODE_HOSTNAME=\"${2:-}\"\n")
	b.WriteString("AUTHKEY=\"${TS_AUTHKEY:?Set TS_AUTHKEY from a chmod 0600 env file before running tailscale_up.sh}\"\n\n")

	fmt.Fprintf(&b, "MESH_SLUG=%s\n", shellQuote(sanitizeSlug(cfg.Metadata.Name)))
	fmt.Fprintf(&b, "ROUTER_TAG=%s\n", shellQuote(routerTag))
	fmt.Fprintf(&b, "WORKER_TAG=%s\n", shellQuote(workerTag))
	fmt.Fprintf(&b, "ACCEPT_DNS=%s\n\n", shellQuote(acceptDNS))

	b.WriteString("TS_BIN=\"$(command -v tailscale || true)\"\n")
	b.WriteString("if [[ -z \"${TS_BIN}\" ]]; then\n")
	b.WriteString("  echo \"ERROR: tailscale CLI not found in PATH\" >&2\n")
	b.WriteString("  exit 1\n")
	b.WriteString("fi\n\n")

	b.WriteString("case \"${ROLE}\" in\n")
	b.WriteString("  router)\n")
	b.WriteString("    ADVERTISE_TAG=\"${ROUTER_TAG}\"\n")
	b.WriteString("    if [[ -z \"${NODE_HOSTNAME}\" ]]; then\n")
	b.WriteString("      NODE_HOSTNAME=\"${MESH_SLUG}-router\"\n")
	b.WriteString("    fi\n")
	b.WriteString("    ;;\n")
	b.WriteString("  worker)\n")
	b.WriteString("    ADVERTISE_TAG=\"${WORKER_TAG}\"\n")
	b.WriteString("    if [[ -z \"${NODE_HOSTNAME}\" ]]; then\n")
	b.WriteString("      echo \"ERROR: worker role requires <node_id> argument\" >&2\n")
	b.WriteString("      exit 1\n")
	b.WriteString("    fi\n")
	b.WriteString("    ;;\n")
	b.WriteString("  *)\n")
	b.WriteString("    echo \"ERROR: role must be 'router' or 'worker' (got '${ROLE}')\" >&2\n")
	b.WriteString("    exit 1\n")
	b.WriteString("    ;;\n")
	b.WriteString("esac\n\n")

	b.WriteString("TS_ARGS=(\n")
	b.WriteString("  up\n")
	b.WriteString("  --authkey=\"${AUTHKEY}\"\n")
	b.WriteString("  --hostname=\"${NODE_HOSTNAME}\"\n")
	b.WriteString("  --advertise-tags=\"${ADVERTISE_TAG}\"\n")
	b.WriteString("  --accept-dns=\"${ACCEPT_DNS}\"\n")
	if useTailscaleSSH {
		b.WriteString("  --ssh\n")
	}
	b.WriteString(")\n\n")

	b.WriteString("# Planned bare-metal nodes (sorted by node_id):\n")
	for _, n := range sortedNodes {
		tsIP := strings.TrimSpace(n.TailscaleIP)
		if tsIP == "" {
			tsIP = "unassigned"
		}
		fmt.Fprintf(&b, "#   %-28s vendor=%-10s sku=%-14s tailscale_ip=%s\n", n.NodeID, n.Vendor, n.SKU, tsIP)
	}
	b.WriteString("\n")

	b.WriteString("echo \"==> Enrolling ${NODE_HOSTNAME} into Tailnet with tag ${ADVERTISE_TAG}\"\n")
	b.WriteString("\"${TS_BIN}\" \"${TS_ARGS[@]}\"\n")
	b.WriteString("\"${TS_BIN}\" ip -4\n")
	return b.Bytes()
}
