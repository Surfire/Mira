#!/usr/bin/env python3
"""Verify that all locale JSON files share the exact same key set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCALES_DIR = ROOT / "locales"


def main() -> int:
    files = sorted(LOCALES_DIR.glob("*.json"))
    if len(files) < 2:
        print(f"expected at least 2 locale files in {LOCALES_DIR}", file=sys.stderr)
        return 1

    loaded: dict[str, set[str]] = {}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip()
            for k, v in data.items()
        ):
            print(f"invalid locale map in {path.name}", file=sys.stderr)
            return 1
        loaded[path.name] = set(data.keys())

    baseline_name = files[0].name
    baseline_keys = loaded[baseline_name]
    failed = False
    for name, keys in loaded.items():
        missing = sorted(baseline_keys - keys)
        extra = sorted(keys - baseline_keys)
        if missing or extra:
            failed = True
            print(f"locale mismatch in {name} vs {baseline_name}: missing={missing} extra={extra}", file=sys.stderr)

    if failed:
        return 1
    print(f"i18n check passed: {len(files)} locales, {len(baseline_keys)} keys each")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
