# Security Policy

## Supported Versions

Security and privacy fixes are provided on `main` and the latest release tag.

## Reporting a Vulnerability

Please **do not** report security or privacy vulnerabilities in public GitHub Issues or Discussions.
Use GitHub's Private Vulnerability Reporting instead:

- <https://github.com/Surfire/Mira/security/advisories/new>

## Security & Privacy Boundaries

Mira orchestrates local and remote AI workloads (LLMs, VLMs, voice cloning, ASR, image/video generation). Reports affecting these boundaries are treated as high priority:

- **Network & auth isolation**: Bypassing loopback binding (`127.0.0.1`) or Bearer token checks on `/v1/*` and control endpoints
- **Workflow sandbox & command injection**: Unintended shell injection via model IDs, voice names, or remote SSH arguments
- **Local data & voice privacy**: Unintended outbound transmission of local prompts, reference voice recordings, or private transcripts to remote nodes when local execution was requested
- **Resource teardown**: Leaking GPU/VRAM processes on remote nodes after request cancellation or timeout
- **Release & packaging integrity**: Tampering or verification bypasses in release checksums, installers, or provenance attestations

## Verifying Release Provenance

Official release binaries, archives, and `SHA256SUMS.txt` are accompanied by GitHub Artifact Attestations (SLSA Build Provenance) signed via short-lived OIDC certificates during the official release workflow.

1. Verify SHA-256 checksums against `SHA256SUMS.txt`:
   ```sh
   shasum -a 256 -c SHA256SUMS.txt
   ```
2. Verify build provenance with the [GitHub CLI](https://cli.github.com/):
   ```sh
   gh attestation verify <ARTIFACT_PATH> --repo Surfire/Mira
   ```

