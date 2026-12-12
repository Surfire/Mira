#!/usr/bin/env python3
"""Prevent accidental leakage of private local paths, LAN/Tailscale IPs, or secrets."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "target", ".build", "dist", "node_modules", ".venv", "__pycache__"}

FORBIDDEN_PATTERNS = [
    ("absolute_macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("absolute_linux_user_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("rfc1918_192_ip", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918_10_ip", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    (
        "rfc1918_172_ip",
        re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
    ),
    ("tailscale_cgnat_ip", re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("tailscale_domain", re.compile(r"\.ts\.net\b")),
    (
        "personal_project_or_host",
        re.compile(r"\b(?:synapse-omlx|type4me|surfire-server)\b", re.IGNORECASE),
    ),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]+\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]+\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")),
    ("openai_proj_key", re.compile(r"\bsk-proj-[A-Za-z0-9_-]{10,}\b")),
]


# Synthetic placeholder literals intentionally used in unit tests (not real host IPs).
ALLOWLISTED_TEST_LITERALS = ("user@10.0.0.5",)


def main() -> int:
    violations: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name == "check-sanitized.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(text.splitlines(), 1):
            sanitized_line = line
            for literal in ALLOWLISTED_TEST_LITERALS:
                sanitized_line = sanitized_line.replace(literal, "")
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(sanitized_line):
                    violations.append(f"{rel}:{lineno}: matched {label}")

    if violations:
        for item in violations:
            print(f"PRIVACY VIOLATION: {item}", file=sys.stderr)
        return 1
    print("sanitization check passed: no private paths or internal IPs found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
