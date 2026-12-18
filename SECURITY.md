# Security Policy

## Supported versions

Security fixes are applied to the latest release on the `main` branch.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub Security Advisories:

https://github.com/Zyw052/tiermem-core/security/advisories/new

Do not open a public issue for suspected vulnerabilities. Include steps to reproduce, affected versions, impact, and any relevant configuration with secrets removed.

## Deployment hardening

- Bind to loopback (`TIERMEM_HOST=127.0.0.1`) unless you terminate TLS and authentication in front of the service.
- Set `TIERMEM_ALLOW_LOCALHOST=false` for containers and public deployments, and configure `TIERMEM_TOKENS` (or a Web auth session).
- Place public deployments behind HTTPS and require `Authorization: Bearer <token>`.
- Store `tiermem.env` outside the repository with mode `600`; the database directory is stored with restrictive permissions.
- Keep backups through the built-in `VACUUM INTO` snapshot API instead of copying live WAL files.
- Use the Write Gate (`gate=true` or `POST /api/write-gate`) to reject secrets before they enter long-term memory.
