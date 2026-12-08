#!/usr/bin/env python3
"""Verify locale JSON validity, key parity, placeholder parity, and web usage coverage."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCALES_DIR = ROOT / "locales"
WEB_DIR = ROOT / "web"

PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
HTML_I18N_RE = re.compile(r'data-i18n(?:-(?:placeholder|title))?="([^"]+)"')
JS_T_CALL_RE = re.compile(r'\bt\(\s*"([a-zA-Z0-9_.-]+)"')


def load_locale_strict(path: Path) -> dict[str, str]:
    """Parse JSON while rejecting duplicate keys, non-strings, or empty values."""
    duplicates: list[str] = []

    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj: dict[str, object] = {}
        for k, v in pairs:
            if k in obj:
                duplicates.append(k)
            obj[k] = v
        return obj

    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, object_pairs_hook=reject_duplicates)
    if duplicates:
        raise ValueError(f"duplicate keys in {path.name}: {sorted(set(duplicates))}")
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: root must be a JSON object")
    for k, v in data.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{path.name}: invalid empty key")
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{path.name}: empty or non-string value for key '{k}'")
    return data


def collect_web_static_keys() -> set[str]:
    keys: set[str] = set()
    index_html = WEB_DIR / "index.html"
    if index_html.is_file():
        for m in HTML_I18N_RE.finditer(index_html.read_text(encoding="utf-8")):
            keys.add(m.group(1))
    js_files = [WEB_DIR / "app.js", *sorted((WEB_DIR / "js").glob("*.js"))]
    for path in js_files:
        if path.is_file():
            for m in JS_T_CALL_RE.finditer(path.read_text(encoding="utf-8")):
                keys.add(m.group(1))
    return keys


def main() -> int:
    files = sorted(LOCALES_DIR.glob("*.json"))
    if len(files) < 2:
        print(f"expected at least 2 locale files in {LOCALES_DIR}", file=sys.stderr)
        return 1

    loaded: dict[str, dict[str, str]] = {}
    for path in files:
        try:
            loaded[path.name] = load_locale_strict(path)
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"invalid locale file {path.name}: {exc}", file=sys.stderr)
            return 1

    baseline_name = files[0].name
    baseline_map = loaded[baseline_name]
    baseline_keys = set(baseline_map.keys())
    failed = False

    # 1:1 key parity and placeholder parity across locales
    for name, mapping in loaded.items():
        keys = set(mapping.keys())
        missing = sorted(baseline_keys - keys)
        extra = sorted(keys - baseline_keys)
        if missing or extra:
            failed = True
            print(
                f"locale mismatch in {name} vs {baseline_name}: missing={missing} extra={extra}",
                file=sys.stderr,
            )
            continue
        for k in sorted(baseline_keys):
            base_ph = set(PLACEHOLDER_RE.findall(baseline_map[k]))
            cur_ph = set(PLACEHOLDER_RE.findall(mapping[k]))
            if base_ph != cur_ph:
                failed = True
                print(
                    f"placeholder mismatch for '{k}' in {name} ({sorted(cur_ph)}) vs {baseline_name} ({sorted(base_ph)})",
                    file=sys.stderr,
                )

    # Verify all static keys referenced by web/index.html and web/**/*.js exist
    referenced = collect_web_static_keys()
    missing_from_locales = sorted(referenced - baseline_keys)
    if missing_from_locales:
        failed = True
        print(
            f"web UI references missing locale keys: {missing_from_locales}",
            file=sys.stderr,
        )

    if failed:
        return 1

    print(
        f"i18n check passed: {len(files)} locales, {len(baseline_keys)} keys each, "
        f"{len(referenced)} static web keys verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
