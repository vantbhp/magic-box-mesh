// SPDX-License-Identifier: Apache-2.0

package emitter

import (
	"bytes"
	"fmt"
	"net"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

var sshUserRE = regexp.MustCompile(`^[a-zA-Z0-9._-]+$`)

type resolvedSSHSettings struct {
	User          string
	Port          int
	IdentityEnv   string
	StrictHostKey string
}

type nodePoolBinding struct {
	PoolID       string
	ModelID      string
	Engine       string
	PatchMode    planner.PatchMode
	PatchEnvVar  string
	PatchValue   string
	PatchBit     string
	KillSwitch   string
	SliceIDs     []string
	SlicePortStr []string
}

func buildSSHArtifacts(cfg *planner.MeshConfig, plan *planner.PlanReport, imageRef string) ([]plannedArtifact, error) {
	sshCfg, err := resolveSSHSettings(cfg.Network.SSH)
	if err != nil {
		return nil, err
	}

	sortedNodes := make([]planner.NodeConfig, len(cfg.Nodes))
	copy(sortedNodes, cfg.Nodes)
	sort.Slice(sortedNodes, func(i, j int) bool {
		return sortedNodes[i].NodeID < sortedNodes[j].NodeID
	})

	for _, n := range sortedNodes {
		host := resolveNodeSSHHost(n)
		if host == "" || strings.ContainsAny(host, " \t\r\n;|&$`'\"\\") {
			return nil, fmt.Errorf("emitter: unsafe SSH host %q for node %q", host, n.NodeID)
		}
	}

	adminAddr, err := planner.ClassifyListenAddr(cfg.Network.ListenAdmin)
	if err != nil {
		return nil, fmt.Errorf("emitter: invalid listen_admin %q: %w", cfg.Network.ListenAdmin, err)
	}

	deployBytes := renderDeploySSHScript(cfg, plan, sshCfg, sortedNodes, imageRef)
	verifyBytes, err := renderVerifyMeshScript(cfg, sshCfg, sortedNodes, adminAddr)
	if err != nil {
		return nil, err
	}
	systemdBytes := renderSystemdUnit(cfg)

	return []plannedArtifact{
		{
			RelPath: "deploy_ssh.sh",
			Kind:    "ssh_bootstrap",
			Mode:    0o755,
			Content: deployBytes,
		},
		{
			RelPath: "verify_mesh.sh",
			Kind:    "ssh_verify",
			Mode:    0o755,
			Content: verifyBytes,
		},
		{
			RelPath: "magic-box-mesh.service",
			Kind:    "systemd_unit",
			Mode:    0o644,
			Content: systemdBytes,
		},
	}, nil
}

func resolveSSHSettings(in *planner.SSHConfig) (resolvedSSHSettings, error) {
	out := resolvedSSHSettings{
		User:          "ubuntu",
		Port:          22,
		IdentityEnv:   "MAGIC_BOX_SSH_KEY",
		StrictHostKey: "accept-new",
	}
	if in == nil {
		return out, nil
	}
	if trimmed := strings.TrimSpace(in.DefaultUser); trimmed != "" {
		out.User = trimmed
	}
	if in.Port != 0 {
		out.Port = in.Port
	}
	if trimmed := strings.TrimSpace(in.IdentityFileEnv); trimmed != "" {
		out.IdentityEnv = trimmed
	}
	if trimmed := strings.TrimSpace(in.StrictHostKey); trimmed != "" {
		out.StrictHostKey = trimmed
	}

	if !sshUserRE.MatchString(out.User) {
		return resolvedSSHSettings{}, fmt.Errorf("emitter: invalid SSH default_user %q", out.User)
	}
	if out.Port < 1 || out.Port > 65535 {
		return resolvedSSHSettings{}, fmt.Errorf("emitter: invalid SSH port %d (must be 1..65535)", out.Port)
	}
	if !envVarNameRE.MatchString(out.IdentityEnv) {
		return resolvedSSHSettings{}, fmt.Errorf("emitter: invalid SSH identity_file_env %q", out.IdentityEnv)
	}
	if out.StrictHostKey != "accept-new" && out.StrictHostKey != "yes" {
		return resolvedSSHSettings{}, fmt.Errorf("emitter: refusing insecure ssh.strict_host_key %q (must be \"accept-new\" or \"yes\")", out.StrictHostKey)
	}
	return out, nil
}

func resolveNodeSSHHost(n planner.NodeConfig) string {
	if host := strings.TrimSpace(n.SSHHost); host != "" {
		return host
	}
	if ip := strings.TrimSpace(n.TailscaleIP); ip != "" {
		return ip
	}
	return strings.TrimSpace(n.NodeID)
}

func collectNodePoolBindings(cfg *planner.MeshConfig, node planner.NodeConfig) []nodePoolBinding {
	sortedPools := make([]planner.PoolConfig, len(cfg.Pools))
	copy(sortedPools, cfg.Pools)
	sort.Slice(sortedPools, func(i, j int) bool { return sortedPools[i].PoolID < sortedPools[j].PoolID })

	var bindings []nodePoolBinding
	for _, p := range sortedPools {
		var sliceIDs []string
		var endpoints []string
		sortedSlices := make([]planner.SliceConfig, len(p.Slices))
		copy(sortedSlices, p.Slices)
		sort.Slice(sortedSlices, func(i, j int) bool { return sortedSlices[i].SliceID < sortedSlices[j].SliceID })
		for _, sl := range sortedSlices {
			if sl.NodeID != node.NodeID {
				continue
			}
			sliceIDs = append(sliceIDs, sl.SliceID)
			endpoints = append(endpoints, sl.Endpoint)
		}
		if len(sliceIDs) == 0 {
			continue
		}

		patchBit := "0"
		if p.PatchMode == planner.PatchSurgical {
			patchBit = "1"
		}
		patchEnv := resolvePoolPatchEnvVar(p, node)
		patchValue := patchBit
		if patchEnv == "NKI_KERNEL_POLICY" {
			if p.PatchMode == planner.PatchSurgical {
				patchValue = "nki_first"
			} else {
				patchValue = "fallback_only"
			}
		}
		killSwitch := ""
		if prof, ok := planner.LookupHardwareProfile(node.SKU); ok {
			killSwitch = prof.PatchKillSwitchEnv
		}

		bindings = append(bindings, nodePoolBinding{
			PoolID:       p.PoolID,
			ModelID:      p.ModelID,
			Engine:       p.Engine,
			PatchMode:    p.PatchMode,
			PatchEnvVar:  patchEnv,
			PatchValue:   patchValue,
			PatchBit:     patchBit,
			KillSwitch:   killSwitch,
			SliceIDs:     sliceIDs,
			SlicePortStr: endpoints,
		})
	}
	return bindings
}

func resolvePoolPatchEnvVar(p planner.PoolConfig, node planner.NodeConfig) string {
	if env := strings.TrimSpace(p.PatchEnvVar); env != "" {
		return env
	}
	switch node.Hypervisor.Kind {
	case planner.HypervisorCUDA:
		return "CUDA_BOX_USE_PATCH"
	case planner.HypervisorROCm:
		return "ROCM_BOX_USE_PATCH"
	case planner.HypervisorNKI:
		return "NKI_KERNEL_POLICY"
	case planner.HypervisorTPU:
		return "TPU_BOX_USE_PATCH"
	}
	switch node.Vendor {
	case planner.VendorNVIDIA:
		return "CUDA_BOX_USE_PATCH"
	case planner.VendorAMD:
		return "ROCM_BOX_USE_PATCH"
	case planner.VendorAWSNeuron:
		return "NKI_KERNEL_POLICY"
	case planner.VendorGoogleTPU:
		return "TPU_BOX_USE_PATCH"
	default:
		return "MAGIC_BOX_USE_PATCH"
	}
}

func hypervisorDiagnosticCmd(kind planner.HypervisorKind) string {
	switch kind {
	case planner.HypervisorCUDA:
		return "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
	case planner.HypervisorROCm:
		return "amd-smi static --asic"
	case planner.HypervisorNKI:
		return "neuron-ls"
	case planner.HypervisorTPU:
		return "tpu-info"
	default:
		return "uname -a"
	}
}

func renderDeploySSHScript(
	cfg *planner.MeshConfig,
	plan *planner.PlanReport,
	sshCfg resolvedSSHSettings,
	sortedNodes []planner.NodeConfig,
	imageRef string,
) []byte {
	var b bytes.Buffer
	b.WriteString("#!/usr/bin/env bash\n")
	b.WriteString("# SPDX-License-Identifier: Apache-2.0\n")
	fmt.Fprintf(&b, "# Bare-metal SSH bootstrap and preflight script for mesh %q (cluster_id=%s)\n", cfg.Metadata.Name, cfg.Metadata.ClusterID)
	fmt.Fprintf(&b, "# Planned topology: nodes=%d pools=%d slices=%d total_hbm_gib=%.2f\n",
		plan.NodeCount, plan.PoolCount, plan.SliceCount, plan.TotalHBMGiB)
	b.WriteString("# Usage:\n")
	fmt.Fprintf(&b, "#   export %s=\"$HOME/.ssh/id_ed25519\"  # ensure chmod 0600\n", sshCfg.IdentityEnv)
	b.WriteString("#   ./deploy_ssh.sh [--dry-run]\n\n")
	b.WriteString("set -euo pipefail\n\n")

	b.WriteString("DRY_RUN=0\n")
	b.WriteString("if [[ \"${1:-}\" == \"--dry-run\" ]]; then\n")
	b.WriteString("  DRY_RUN=1\n")
	b.WriteString("fi\n\n")

	fmt.Fprintf(&b, "MESH_NAME=%s\n", shellQuote(cfg.Metadata.Name))
	fmt.Fprintf(&b, "ROUTER_IMAGE=%s\n", shellQuote(imageRef))
	fmt.Fprintf(&b, "SSH_USER=%s\n", shellQuote(sshCfg.User))
	fmt.Fprintf(&b, "SSH_PORT=%d\n", sshCfg.Port)
	fmt.Fprintf(&b, "SSH_KEY=\"${%s:?Set %s to the path of your chmod 0600 SSH private key}\"\n\n", sshCfg.IdentityEnv, sshCfg.IdentityEnv)

	b.WriteString("if [[ ! -f \"${SSH_KEY}\" ]]; then\n")
	b.WriteString("  echo \"ERROR: SSH private key file not found at ${SSH_KEY}\" >&2\n")
	b.WriteString("  exit 1\n")
	b.WriteString("fi\n\n")

	b.WriteString("SSH_OPTS=(\n")
	b.WriteString("  -i \"${SSH_KEY}\"\n")
	b.WriteString("  -p \"${SSH_PORT}\"\n")
	b.WriteString("  -o BatchMode=yes\n")
	b.WriteString("  -o ConnectTimeout=10\n")
	fmt.Fprintf(&b, "  -o StrictHostKeyChecking=%s\n", sshCfg.StrictHostKey)
	b.WriteString("  -o IdentitiesOnly=yes\n")
	b.WriteString(")\n\n")

	b.WriteString("run_remote_preflight() {\n")
	b.WriteString("  local node_id=\"$1\"\n")
	b.WriteString("  local ssh_host=\"$2\"\n")
	b.WriteString("  local hypervisor=\"$3\"\n")
	b.WriteString("  local stack_ref=\"$4\"\n")
	b.WriteString("  local hw_cmd=\"$5\"\n")
	b.WriteString("  local env_exports=\"$6\"\n")
	b.WriteString("  echo \"==> [${node_id}] target=${SSH_USER}@${ssh_host} hypervisor=${hypervisor}\"\n")
	b.WriteString("  echo \"    pool patch exports: ${env_exports}\"\n")
	b.WriteString("  if [[ -n \"${stack_ref}\" ]]; then\n")
	b.WriteString("    echo \"    sibling stack_config_ref: ${stack_ref}\"\n")
	b.WriteString("  fi\n")
	b.WriteString("  if [[ \"${DRY_RUN}\" == \"1\" ]]; then\n")
	b.WriteString("    echo \"    [dry-run] ssh ${SSH_OPTS[*]} ${SSH_USER}@${ssh_host} -- check ${hypervisor} (${hw_cmd})\"\n")
	b.WriteString("    return 0\n")
	b.WriteString("  fi\n")
	b.WriteString("  ssh \"${SSH_OPTS[@]}\" \"${SSH_USER}@${ssh_host}\" bash -s -- \"${node_id}\" \"${hypervisor}\" \"${stack_ref}\" \"${hw_cmd}\" <<'REMOTE_EOF'\n")
	b.WriteString("set -euo pipefail\n")
	b.WriteString("r_node=\"$1\"\n")
	b.WriteString("r_hypervisor=\"$2\"\n")
	b.WriteString("r_stack_ref=\"$3\"\n")
	b.WriteString("r_hw_cmd=\"$4\"\n")
	b.WriteString("echo \"[${r_node}] host=$(hostname) hypervisor=${r_hypervisor}\"\n")
	b.WriteString("if [[ -n \"${r_stack_ref}\" && -f \"${r_stack_ref}\" ]]; then\n")
	b.WriteString("  echo \"[${r_node}] verified sibling stack config: ${r_stack_ref}\"\n")
	b.WriteString("elif [[ -n \"${r_stack_ref}\" ]]; then\n")
	b.WriteString("  echo \"[${r_node}] WARN: sibling stack config not found at ${r_stack_ref}\" >&2\n")
	b.WriteString("fi\n")
	b.WriteString("hw_bin=\"${r_hw_cmd%% *}\"\n")
	b.WriteString("resolved_bin=\"$(command -v \"${hw_bin}\" || true)\"\n")
	b.WriteString("if [[ -n \"${resolved_bin}\" ]]; then\n")
	b.WriteString("  echo \"[${r_node}] hardware probe binary available: ${resolved_bin}\"\n")
	b.WriteString("else\n")
	b.WriteString("  echo \"[${r_node}] WARN: hardware probe binary ${hw_bin} not in PATH\" >&2\n")
	b.WriteString("fi\n")
	b.WriteString("REMOTE_EOF\n")
	b.WriteString("}\n\n")

	b.WriteString("# Deterministic bare-metal node bootstrap sequence (sorted by node_id):\n")
	for _, node := range sortedNodes {
		host := resolveNodeSSHHost(node)
		bindings := collectNodePoolBindings(cfg, node)
		hwCmd := hypervisorDiagnosticCmd(node.Hypervisor.Kind)

		fmt.Fprintf(&b, "# --- Node: %s (vendor=%s sku=%s arch=%s fabric=%s hypervisor=%s) ---\n",
			node.NodeID, node.Vendor, node.SKU, node.Arch, node.FabricDomainID, node.Hypervisor.Kind)
		if node.Hypervisor.StackConfigRef != "" {
			fmt.Fprintf(&b, "# Sibling hypervisor stack ref (%s): %s\n", node.Hypervisor.Kind, node.Hypervisor.StackConfigRef)
		}

		exportTokens := make([]string, 0, len(bindings)*2)
		for _, pb := range bindings {
			fmt.Fprintf(&b, "# Pool %s (model=%s engine=%s patch_mode=%s slices=%s):\n",
				pb.PoolID, pb.ModelID, pb.Engine, pb.PatchMode, strings.Join(pb.SliceIDs, ","))
			fmt.Fprintf(&b, "#   export %s=%s USE_PATCH=%s\n", pb.PatchEnvVar, pb.PatchValue, pb.PatchBit)
			exportTokens = append(exportTokens, fmt.Sprintf("%s=%s", pb.PatchEnvVar, pb.PatchValue))
			if pb.KillSwitch != "" && pb.KillSwitch != pb.PatchEnvVar {
				fmt.Fprintf(&b, "#   export %s=%s\n", pb.KillSwitch, pb.PatchMode)
				exportTokens = append(exportTokens, fmt.Sprintf("%s=%s", pb.KillSwitch, pb.PatchMode))
			}
		}
		if len(exportTokens) == 0 {
			exportTokens = append(exportTokens, "USE_PATCH=0")
		}
		exportSummary := strings.Join(dedupeSortedStrings(exportTokens), " ")

		fmt.Fprintf(&b, "run_remote_preflight %s %s %s %s %s %s\n\n",
			shellQuote(node.NodeID),
			shellQuote(host),
			shellQuote(string(node.Hypervisor.Kind)),
			shellQuote(node.Hypervisor.StackConfigRef),
			shellQuote(hwCmd),
			shellQuote(exportSummary),
		)
	}

	b.WriteString("echo \"==> Preflight complete for mesh ${MESH_NAME}.\"\n")
	b.WriteString("echo \"    Router deployment options:\"\n")
	b.WriteString("echo \"      1) Docker Compose: cp .env.mesh.example .env.mesh && chmod 0600 .env.mesh && docker compose -f docker-compose.mesh.yml --env-file .env.mesh up -d\"\n")
	b.WriteString("echo \"      2) Bare-metal systemd: install -m 0644 magic-box-mesh.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable --now magic-box-mesh\"\n")
	b.WriteString("echo \"      3) Container image reference: ${ROUTER_IMAGE}\"\n")
	return b.Bytes()
}

func renderVerifyMeshScript(
	cfg *planner.MeshConfig,
	sshCfg resolvedSSHSettings,
	sortedNodes []planner.NodeConfig,
	adminAddr planner.AddrClassification,
) ([]byte, error) {
	adminHostPort := net.JoinHostPort(adminAddr.Host, strconv.Itoa(adminAddr.Port))

	type sliceHealthTarget struct {
		SliceID   string
		NodeID    string
		HealthURL string
		APIKeyEnv string
	}
	var targets []sliceHealthTarget
	for _, p := range cfg.Pools {
		for _, sl := range p.Slices {
			u, err := url.Parse(strings.TrimSpace(sl.Endpoint))
			if err != nil {
				return nil, fmt.Errorf("emitter: invalid slice endpoint %q for %q: %w", sl.Endpoint, sl.SliceID, err)
			}
			healthPath := strings.TrimSpace(sl.HealthPath)
			if healthPath == "" {
				healthPath = "/health"
			}
			if !strings.HasPrefix(healthPath, "/") {
				healthPath = "/" + healthPath
			}
			base := strings.TrimRight(u.String(), "/")
			targets = append(targets, sliceHealthTarget{
				SliceID:   sl.SliceID,
				NodeID:    sl.NodeID,
				HealthURL: base + healthPath,
				APIKeyEnv: strings.TrimSpace(sl.APIKeyEnv),
			})
		}
	}
	sort.Slice(targets, func(i, j int) bool {
		return targets[i].SliceID < targets[j].SliceID
	})

	var b bytes.Buffer
	b.WriteString("#!/usr/bin/env bash\n")
	b.WriteString("# SPDX-License-Identifier: Apache-2.0\n")
	fmt.Fprintf(&b, "# Post-deployment health verification script for mesh %q (cluster_id=%s)\n", cfg.Metadata.Name, cfg.Metadata.ClusterID)
	b.WriteString("# Usage: ./verify_mesh.sh [--check-ssh]\n\n")
	b.WriteString("set -euo pipefail\n\n")

	b.WriteString("CHECK_SSH=0\n")
	b.WriteString("if [[ \"${1:-}\" == \"--check-ssh\" ]]; then\n")
	b.WriteString("  CHECK_SSH=1\n")
	b.WriteString("fi\n\n")

	fmt.Fprintf(&b, "ADMIN_BASE_URL=%s\n", shellQuote("http://"+adminHostPort))
	fmt.Fprintf(&b, "SSH_USER=%s\n", shellQuote(sshCfg.User))
	fmt.Fprintf(&b, "SSH_PORT=%d\n", sshCfg.Port)
	b.WriteString("FAILURES=0\n\n")

	b.WriteString("probe_http() {\n")
	b.WriteString("  local label=\"$1\"\n")
	b.WriteString("  local target_url=\"$2\"\n")
	b.WriteString("  local api_key_env=\"${3:-}\"\n")
	b.WriteString("  local mesh_bin=\"$(command -v magic-box-mesh || true)\"\n")
	b.WriteString("  if [[ -n \"${mesh_bin}\" ]]; then\n")
	b.WriteString("    local hc_args=(healthcheck --url \"${target_url}\" --timeout 5s)\n")
	b.WriteString("    if [[ -n \"${api_key_env}\" ]]; then\n")
	b.WriteString("      hc_args+=(--bearer-env \"${api_key_env}\")\n")
	b.WriteString("    fi\n")
	b.WriteString("    if \"${mesh_bin}\" \"${hc_args[@]}\"; then\n")
	b.WriteString("      echo \"PASS  ${label} (${target_url})\"\n")
	b.WriteString("      return 0\n")
	b.WriteString("    fi\n")
	b.WriteString("  else\n")
	b.WriteString("    local curl_bin=\"$(command -v curl || true)\"\n")
	b.WriteString("    local probe_body=\"\"\n")
	b.WriteString("    local curl_args=(--fail --silent --show-error --max-time 5)\n")
	b.WriteString("    if [[ -n \"${api_key_env}\" && -n \"${!api_key_env:-}\" ]]; then\n")
	b.WriteString("      curl_args+=(-H \"Authorization: Bearer ${!api_key_env}\")\n")
	b.WriteString("    fi\n")
	b.WriteString("    if [[ -n \"${curl_bin}\" ]] && probe_body=\"$(\"${curl_bin}\" \"${curl_args[@]}\" \"${target_url}\")\"; then\n")
	b.WriteString("      : \"${probe_body}\"\n")
	b.WriteString("      echo \"PASS  ${label} (${target_url})\"\n")
	b.WriteString("      return 0\n")
	b.WriteString("    fi\n")
	b.WriteString("  fi\n")
	b.WriteString("  echo \"FAIL  ${label} (${target_url})\" >&2\n")
	b.WriteString("  FAILURES=$((FAILURES + 1))\n")
	b.WriteString("}\n\n")

	b.WriteString("echo \"==> Verifying router admin health endpoints\"\n")
	b.WriteString("probe_http \"router:healthz\" \"${ADMIN_BASE_URL}/healthz\" \"\"\n")
	b.WriteString("probe_http \"router:readyz\" \"${ADMIN_BASE_URL}/readyz\" \"\"\n\n")

	b.WriteString("echo \"==> Verifying backend inference slices (sorted by slice_id)\"\n")
	for _, t := range targets {
		fmt.Fprintf(&b, "probe_http %s %s %s\n",
			shellQuote(fmt.Sprintf("slice:%s@%s", t.SliceID, t.NodeID)),
			shellQuote(t.HealthURL),
			shellQuote(t.APIKeyEnv),
		)
	}
	b.WriteString("\n")

	b.WriteString("if [[ \"${CHECK_SSH}\" == \"1\" ]]; then\n")
	fmt.Fprintf(&b, "  SSH_KEY=\"${%s:?Set %s to verify SSH host reachability}\"\n", sshCfg.IdentityEnv, sshCfg.IdentityEnv)
	b.WriteString("  SSH_OPTS=(\n")
	b.WriteString("    -i \"${SSH_KEY}\"\n")
	b.WriteString("    -p \"${SSH_PORT}\"\n")
	b.WriteString("    -o BatchMode=yes\n")
	b.WriteString("    -o ConnectTimeout=10\n")
	fmt.Fprintf(&b, "    -o StrictHostKeyChecking=%s\n", sshCfg.StrictHostKey)
	b.WriteString("    -o IdentitiesOnly=yes\n")
	b.WriteString("  )\n")
	b.WriteString("  echo \"==> Verifying SSH host reachability (sorted by node_id)\"\n")
	for _, n := range sortedNodes {
		host := resolveNodeSSHHost(n)
		fmt.Fprintf(&b, "  if ssh \"${SSH_OPTS[@]}\" \"${SSH_USER}@\"%s true; then\n", shellQuote(host))
		fmt.Fprintf(&b, "    echo \"PASS  ssh:%s (%s)\"\n", n.NodeID, host)
		b.WriteString("  else\n")
		fmt.Fprintf(&b, "    echo \"FAIL  ssh:%s (%s)\" >&2\n", n.NodeID, host)
		b.WriteString("    FAILURES=$((FAILURES + 1))\n")
		b.WriteString("  fi\n")
	}
	b.WriteString("fi\n\n")

	b.WriteString("if [[ \"${FAILURES}\" -gt 0 ]]; then\n")
	b.WriteString("  echo \"Mesh verification failed with ${FAILURES} failure(s).\" >&2\n")
	b.WriteString("  exit 1\n")
	b.WriteString("fi\n")
	b.WriteString("echo \"All mesh verification checks passed.\"\n")
	return b.Bytes(), nil
}

func renderSystemdUnit(cfg *planner.MeshConfig) []byte {
	drainSec := 35
	if cfg.Routing.ShutdownDrainTimeoutMs > 0 {
		drainSec = (cfg.Routing.ShutdownDrainTimeoutMs / 1000) + 5
		if drainSec < 10 {
			drainSec = 10
		}
	}

	var b bytes.Buffer
	b.WriteString("# SPDX-License-Identifier: Apache-2.0\n")
	fmt.Fprintf(&b, "# Bare-metal systemd service unit for magic-box-mesh (%s / %s)\n", cfg.Metadata.Name, cfg.Metadata.ClusterID)
	b.WriteString("# Install:\n")
	b.WriteString("#   sudo install -d -m 0750 /etc/magic-box-mesh\n")
	b.WriteString("#   sudo install -m 0644 mesh.yaml /etc/magic-box-mesh/mesh.yaml\n")
	b.WriteString("#   sudo install -m 0600 .env.mesh /etc/magic-box-mesh/.env.mesh\n")
	b.WriteString("#   sudo install -m 0644 magic-box-mesh.service /etc/systemd/system/magic-box-mesh.service\n")
	b.WriteString("#   sudo systemctl daemon-reload && sudo systemctl enable --now magic-box-mesh\n\n")

	b.WriteString("[Unit]\n")
	fmt.Fprintf(&b, "Description=MagicBoxMesh Multi-Vendor Inference Router (%s)\n", cfg.Metadata.Name)
	b.WriteString("After=network-online.target tailscaled.service\n")
	b.WriteString("Wants=network-online.target\n\n")

	b.WriteString("[Service]\n")
	b.WriteString("Type=simple\n")
	b.WriteString("User=magicbox\n")
	b.WriteString("Group=magicbox\n")
	b.WriteString("EnvironmentFile=-/etc/magic-box-mesh/.env.mesh\n")
	b.WriteString("ExecStart=/usr/local/bin/magic-box-mesh serve --mesh /etc/magic-box-mesh/mesh.yaml --log-format json\n")
	b.WriteString("Restart=on-failure\n")
	b.WriteString("RestartSec=5s\n")
	fmt.Fprintf(&b, "TimeoutStopSec=%ds\n", drainSec)
	b.WriteString("LimitNOFILE=65536\n")
	b.WriteString("NoNewPrivileges=true\n")
	b.WriteString("ProtectSystem=strict\n")
	b.WriteString("ProtectHome=true\n")
	b.WriteString("PrivateTmp=true\n")
	b.WriteString("CapabilityBoundingSet=\n")
	b.WriteString("AmbientCapabilities=\n")
	b.WriteString("ReadOnlyPaths=/etc/magic-box-mesh\n\n")

	b.WriteString("[Install]\n")
	b.WriteString("WantedBy=multi-user.target\n")
	return b.Bytes()
}
