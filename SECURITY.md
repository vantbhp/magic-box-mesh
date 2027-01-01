# Security Policy

## Trust Boundary & Deployment Model

`magic-box-mesh` is an open-source bare-metal AI inference control plane designed to operate inside a **private or internal network perimeter** (such as a Tailscale Tailnet `100.64.0.0/10`, WireGuard overlay, private VPC, or bare-metal LAN) or behind a trusted enterprise reverse proxy, WAF, or API gateway.

`magic-box-mesh` is **not** intended for direct, unauthenticated public Internet exposure. Operators deploying across multi-tenant or public edges MUST place an authenticated gateway/WAF in front of the data plane, enforce TLS termination, and keep the admin plane isolated on loopback (`127.0.0.1:9090`) or an authenticated private management interface.

## Safe-by-Default Configuration (`v0.1.2-gate2`+)

The following security defaults are enforced automatically unless explicitly opted in by an operator:

| Setting | Default | Security Guarantee |
| :--- | :--- | :--- |
| `network.require_private_bind` | `true` | Blocks wildcard (`0.0.0.0`, `::`) and public routable binds unless both YAML (`require_private_bind: false` + `allow_public_bind: true`) and CLI (`--allow-public-bind`) double-locks are enabled. |
| `network.expose_debug_headers` | `false` | Suppresses internal topology response headers (`X-MagicBox-Node`, `X-MagicBox-Pool`, `X-MagicBox-Slice`, `X-MagicBox-Vendor`, `X-MagicBox-Mesh-State`, `X-MagicBox-Canary-Role`) so internal infrastructure topology is never leaked to callers. |
| `routing.trust_internal_routing_headers` | `false` | Ignores caller-supplied control headers (`X-MagicBox-Vendor`, `X-MBM-Vendor`, `X-MagicBox-Canary`, `X-MagicBox-SLA`, `X-MagicBox-SLA-Tier`, `X-MagicBox-Serving-Role`, `X-MagicBox-Shadow`, `X-MagicBox-Session-ID`) so untrusted callers cannot spoof vendor pinning, canary routing, SLA priority, or shadow suppression. |
| `network.listen_admin` | `127.0.0.1:9090` | Physically isolates `/metrics` and `/admin/v1/*` on a separate `http.Server` on loopback. Any non-loopback or elevated admin bind (`allow_private_admin: true` or `allow_public_admin: true`) requires `network.auth.admin_api_key_env` or `network.auth.admin_bearer_env`, failing closed in `validate`, `doctor`, `serve`, and runtime HTTP handlers (HTTP `401`). |
| Upstream SSRF & Redirect Guards | Enforced | Disables HTTP `3xx` redirect following (`http.ErrUseLastResponse`) across data proxy, shadow dispatch, telemetry scraper, active breaker prober, and `doctor`; blocks cloud metadata and link-local IP ranges (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `100.100.100.200`); enforces `network.allowed_cidrs` across all network modes. |
| Constant-Time Token Verification | Enforced | Verifies bearer tokens and `X-Admin-API-Key` credentials via SHA-256 + `crypto/subtle.ConstantTimeCompare`; rejects inline credentials and raw secret patterns in `mesh.yaml` (`MESH-GUARD-09`, `MESH-DOC-04`). |

## Hardening Recommendations

1. Enable `network.auth.data_plane_bearer_env` and `network.auth.admin_api_key_env` via environment variables injected by your secret manager (never commit tokens into YAML or Git).
2. Leave `network.expose_debug_headers: false` and `routing.trust_internal_routing_headers: false` in production unless an upstream trusted reverse proxy strips external `X-MagicBox-*` headers before forwarding.
3. Keep `network.listen_admin` bound to `127.0.0.1:9090` (or an authenticated Tailnet interface with ACL tags enforced).
4. Restrict `network.allowed_cidrs` to the exact private subnets hosting your inference slices.
5. Configure `routing.normalization.queue_hard_cap`, `kv_hard_cap`, and `fail_fast_on_all_saturated: true` to shed overload proactively with HTTP `429 Too Many Requests`.

## Reporting a Vulnerability

Please do **not** open public GitHub issues for suspected security vulnerabilities.

Report security issues privately via either:
- **Email:** `vantbhp@gmail.com` (include `[SECURITY] magic-box-mesh` in the subject line), or
- **GitHub Security Advisories:** Use the private "Report a vulnerability" workflow on the [`vantbhp/magic-box-mesh`](https://github.com/vantbhp/magic-box-mesh/security/advisories) repository.

Please include:
- Affected version (`magic-box-mesh version --json`), commit SHA, or binary SHA-256.
- Minimal reproduction steps, sanitized config snippet, and expected vs. observed behavior.
- Any relevant threat model assumptions (e.g., trusted reverse proxy vs. direct Tailnet access).

We aim to acknowledge reports within 72 hours and coordinate disclosure once a verified fix is released.
