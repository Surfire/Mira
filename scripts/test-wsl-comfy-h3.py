#!/usr/bin/env python3
"""Deterministic unit tests for workers/wsl_comfy_h3.py optimization policies."""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path
from unittest import mock

WORKER_PATH = Path(__file__).resolve().parent.parent / "workers" / "wsl_comfy_h3.py"
spec = importlib.util.spec_from_file_location("wsl_comfy_h3", WORKER_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_qwen_image21_ref_policy() -> None:
    assert mod.resolve_qwen_image21_ref_policy(0) == (1024, None)
    assert mod.resolve_qwen_image21_ref_policy(1) == (1024, None)
    assert mod.resolve_qwen_image21_ref_policy(2) == (1024, "int8")
    assert mod.resolve_qwen_image21_ref_policy(3) == (768, "int8")
    assert mod.resolve_qwen_image21_ref_policy(4) == (768, "int8")
    assert mod.resolve_qwen_image21_ref_policy(5) == (640, "int8")


def test_build_qwen_image21_graph_attaches_int8_cache_for_multi_ref() -> None:
    with (
        mock.patch.object(mod, "pick_option", side_effect=lambda _c, _k, pref: pref[0]),
        mock.patch.object(mod, "has_node", return_value=True),
    ):
        # Single ref stays 1024 lossless (no QwenImage21Cache node)
        g1, _, m1, _ = mod.build_qwen_image21_graph(
            {"prompt": "solo portrait", "steps": 6, "guidance": 1.0, "width": 1152, "height": 1728},
            ["r1.png"],
        )
        assert g1["4"]["inputs"]["resolution"] == 1024
        assert "qwen_kv_cache" not in g1
        assert "kv_cache_dtype" not in m1
        assert m1["ref_resolution"] == 1024

        # 3 refs uses 768 + QwenImage21Cache(auto, int8) wired into KSampler
        g3, _, m3, _ = mod.build_qwen_image21_graph(
            {"prompt": "trio portrait", "steps": 25, "guidance": 3.0, "width": 1600, "height": 1088},
            ["r1.png", "r2.png", "r3.png"],
        )
        assert g3["4"]["inputs"]["resolution"] == 768
        assert g3["qwen_kv_cache"]["class_type"] == "QwenImage21Cache"
        assert g3["qwen_kv_cache"]["inputs"]["device"] == "auto"
        assert g3["qwen_kv_cache"]["inputs"]["dtype"] == "int8"
        assert g3["6"]["inputs"]["model"] == ["qwen_kv_cache", 0]
        assert m3["kv_cache_dtype"] == "int8"
        assert m3["ref_resolution"] == 768

    # Older ComfyUI without QwenImage21Cache degrades gracefully
    with (
        mock.patch.object(mod, "pick_option", side_effect=lambda _c, _k, pref: pref[0]),
        mock.patch.object(mod, "has_node", return_value=False),
    ):
        g_old, _, m_old, _ = mod.build_qwen_image21_graph(
            {"prompt": "duo", "steps": 25, "guidance": 3.0},
            ["r1.png", "r2.png"],
        )
        assert "qwen_kv_cache" not in g_old
        assert g_old["6"]["inputs"]["model"] == ["1", 0]
        assert "kv_cache_dtype" not in m_old


def test_proc_net_tcp_fast_port_detection() -> None:
    sample_tcp = (
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   2: 0100007F:470D 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 1 1 0\n"
        "  26: 0100007F:46AB 0100007F:9B76 06 00000000:00000000 03:00000D44 00000000     0        0 0 3 0\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fake_tcp = Path(td) / "tcp"
        fake_tcp.write_text(sample_tcp, encoding="utf-8")
        orig_path = mod.Path

        def fake_path(p):
            if str(p) == "/proc/net/tcp":
                return fake_tcp
            if str(p) == "/proc/net/tcp6":
                return Path(td) / "missing_tcp6"
            return orig_path(p)

        with mock.patch.object(mod, "Path", side_effect=fake_path):
            assert mod._is_local_tcp_port_listening(18189) is True   # 0x470D LISTEN (0A)
            assert mod._is_local_tcp_port_listening(18091) is False  # 0x46AB TIME_WAIT (06), not 0A


if __name__ == "__main__":
    test_qwen_image21_ref_policy()
    test_build_qwen_image21_graph_attaches_int8_cache_for_multi_ref()
    test_proc_net_tcp_fast_port_detection()
    print("wsl_comfy_h3 unit tests passed (3/3)")
