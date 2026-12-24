#!/usr/bin/env python3
"""Deterministic unit & loopback HTTP tests for workers/asr_worker.py.

Pure Python 3 stdlib `unittest` (zero network/GPU/model-weight requirements):
  1. Strict pre-read Content-Length validation (400 on invalid/negative/chunked,
     413 on >6 MiB `/transcribe_pcm` and >1 MiB JSON routes BEFORE `rfile.read`).
  2. Cooperative cancellation (`POST /cancel`, newer `gen`, newer `req_seq`
     evicting queued tasks in <10ms without running inference, client TCP socket
     disconnect detection via `MSG_PEEK`, mid-decode `stream=True` token abort,
     and bounded 1024-session LRU tracking).
  3. Phase B `SherpaSenseVoiceBackend` selection on dedicated `_cpu_executor`
     (zero contention while `_mlx_executor` is blocked), built-in aliases,
     explicit `?model=qwen3-asr|mlx` & batch `/transcribe` isolation, idle
     unload, and graceful fallback to Phase A when `sherpa_onnx` or model files
     are missing or fail to load.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
import http.client
import importlib.util
import io
import json
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import wave


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = REPO_ROOT / "workers" / "asr_worker.py"


def _load_asr_worker_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("asr_worker_under_test", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


asr_worker = _load_asr_worker_module()


def _make_pcm16le(duration_ms: int = 100, sample_rate: int = 16000) -> bytes:
    num_samples = max(1, sample_rate * duration_ms // 1000)
    return struct.pack(f"<{num_samples}h", *([1200] * num_samples))


def _write_tiny_wav(path: Path, sample_rate: int = 16000) -> None:
    pcm = _make_pcm16le(100, sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


class _FakeSherpaStream:
    def __init__(self, text: str) -> None:
        self.accepted_sr: int | None = None
        self.accepted_samples: int = 0
        self.result = types.SimpleNamespace(text=text)

    def accept_waveform(self, sample_rate: int, samples: object) -> None:
        self.accepted_sr = sample_rate
        self.accepted_samples = len(samples)  # type: ignore[arg-type]


class _FakeSherpaModule:
    def __init__(
        self,
        decode_fn: object | None = None,
        fail_on_load: bool = False,
    ) -> None:
        self.load_calls = 0
        self.decode_calls = 0
        self.decode_threads: list[str] = []
        self.last_load_kwargs: dict[str, object] = {}
        self._decode_fn = decode_fn
        self._fail_on_load = fail_on_load
        outer = self

        class OfflineRecognizer:
            @staticmethod
            def from_sense_voice(**kwargs: object) -> object:
                outer.load_calls += 1
                outer.last_load_kwargs = dict(kwargs)
                if outer._fail_on_load:
                    raise RuntimeError("corrupt sensevoice onnx header")

                class _Rec:
                    def create_stream(self) -> _FakeSherpaStream:
                        return _FakeSherpaStream("")

                    def decode_stream(self, stream: _FakeSherpaStream) -> None:
                        outer.decode_calls += 1
                        outer.decode_threads.append(threading.current_thread().name)
                        if callable(outer._decode_fn):
                            text = str(outer._decode_fn(outer.decode_calls))
                        else:
                            text = f"sherpa-ok-{outer.decode_calls}"
                        stream.result = types.SimpleNamespace(text=text)

                return _Rec()

        self.OfflineRecognizer = OfflineRecognizer


class _FakeMlxModel:
    def __init__(self, generate_fn: object | None = None) -> None:
        self.calls = 0
        self.threads: list[str] = []
        self._generate_fn = generate_fn

    def generate(
        self,
        audio: object,
        language: str | None = None,
        stream: bool = False,
    ) -> object:
        self.calls += 1
        self.threads.append(threading.current_thread().name)
        if callable(self._generate_fn):
            return self._generate_fn(audio, language, stream, self.calls)
        label = f"mlx-ok-{self.calls}"
        if stream:
            def _gen() -> Iterator[object]:
                yield types.SimpleNamespace(text=label, is_final=False)
                yield types.SimpleNamespace(text="", is_final=True)

            return _gen()
        return types.SimpleNamespace(text=label, segments=[])


class _LiveServerHarness:
    def __init__(self, runtime: object) -> None:
        self.runtime = runtime
        self.server = asr_worker.ThreadingHTTPServer(
            ("127.0.0.1", 0), asr_worker.make_handler(runtime)
        )
        self.server.daemon_threads = True
        self.port = int(self.server.server_address[1])
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self.runtime.shutdown()

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, object]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, payload
        finally:
            conn.close()


class AsrWorkerPhaseBAndCancelTests(unittest.TestCase):
    def _make_sensevoice_dir(self, root: Path, int8: bool = True) -> Path:
        d = root / "sense-voice"
        d.mkdir(parents=True, exist_ok=True)
        (d / "tokens.txt").write_text("<unk> 0\n", encoding="utf-8")
        onnx_name = "model.int8.onnx" if int8 else "model.onnx"
        (d / onnx_name).write_bytes(b"ONNX-FAKE-WEIGHTS")
        return d

    def test_body_size_caps_reject_before_reading_payload(self) -> None:
        mlx_model = _FakeMlxModel()
        with mock.patch.object(asr_worker, "load_model", return_value=mlx_model), mock.patch.object(
            asr_worker, "_default_sherpa_onnx", None
        ):
            rt = asr_worker.AsrRuntime(
                model_path="mock-qwen3-asr",
                idle_unload_secs=0,
                streaming_backend="qwen3-asr",
            )
            harness = _LiveServerHarness(rt)
            try:
                # 1. Invalid / negative Content-Length -> 400 without reading body
                for bad_cl in ("-1", "not-an-int", "1_024", "+16"):
                    with socket.create_connection(("127.0.0.1", harness.port), timeout=3.0) as s:
                        req = (
                            f"POST /transcribe_pcm HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{harness.port}\r\n"
                            f"Content-Length: {bad_cl}\r\n\r\n"
                        ).encode("ascii")
                        s.sendall(req)
                        raw = s.recv(4096).decode("utf-8", errors="replace")
                        self.assertIn("400", raw.splitlines()[0], f"bad_cl={bad_cl}: {raw}")

                # 2. Transfer-Encoding: chunked -> 400
                with socket.create_connection(("127.0.0.1", harness.port), timeout=3.0) as s:
                    req = (
                        f"POST /transcribe_pcm HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{harness.port}\r\n"
                        f"Transfer-Encoding: chunked\r\n\r\n"
                    ).encode("ascii")
                    s.sendall(req)
                    raw = s.recv(4096).decode("utf-8", errors="replace")
                    self.assertIn("400", raw.splitlines()[0], raw)

                # 3. > 6 MiB on /transcribe_pcm -> 413 immediately with ZERO body bytes sent!
                over_pcm = asr_worker.MAX_PCM_BODY_BYTES + 1
                with socket.create_connection(("127.0.0.1", harness.port), timeout=2.0) as s:
                    req = (
                        f"POST /transcribe_pcm HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{harness.port}\r\n"
                        f"Content-Length: {over_pcm}\r\n\r\n"
                    ).encode("ascii")
                    t0 = time.monotonic()
                    s.sendall(req)
                    raw = s.recv(4096).decode("utf-8", errors="replace")
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    self.assertIn("413", raw.splitlines()[0], raw)
                    self.assertLess(elapsed_ms, 200.0)

                # 4. > 1 MiB on JSON routes (/transcribe and /cancel) -> 413 immediately with ZERO body bytes sent!
                over_json = asr_worker.MAX_JSON_BODY_BYTES + 1
                for json_route in ("/transcribe", "/cancel"):
                    with socket.create_connection(("127.0.0.1", harness.port), timeout=2.0) as s:
                        req = (
                            f"POST {json_route} HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{harness.port}\r\n"
                            f"Content-Length: {over_json}\r\n\r\n"
                        ).encode("ascii")
                        s.sendall(req)
                        raw = s.recv(4096).decode("utf-8", errors="replace")
                        self.assertIn("413", raw.splitlines()[0], f"route={json_route}: {raw}")

                self.assertEqual(mlx_model.calls, 0)
            finally:
                harness.close()

    def test_cooperative_cancellation_post_cancel_newer_gen_newer_seq_and_disconnect(self) -> None:
        blocker_entered = threading.Event()
        release_blocker = threading.Event()
        executed_tags: list[str] = []

        def _decode_fn(call_idx: int) -> str:
            if call_idx == 1:
                executed_tags.append("blocker-1")
                blocker_entered.set()
                release_blocker.wait(timeout=5.0)
                return "blocker-done"
            executed_tags.append(f"call-{call_idx}")
            return f"decoded-{call_idx}"

        fake_sherpa = _FakeSherpaModule(decode_fn=_decode_fn)
        mlx_model = _FakeMlxModel()
        pcm = _make_pcm16le(100)

        with tempfile.TemporaryDirectory() as tmp:
            sv_dir = self._make_sensevoice_dir(Path(tmp))
            with mock.patch.object(asr_worker, "load_model", return_value=mlx_model):
                rt = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr",
                    idle_unload_secs=0,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=fake_sherpa,
                )
                queued = {sid: threading.Event() for sid in ("sess-a", "sess-b", "sess-c", "sess-drop")}
                queued_futures: dict[str, Future[tuple[str, float]]] = {}
                dropped = threading.Event()
                await_future = rt._await_future_with_cancel

                def observe_queued(
                    future: Future[tuple[str, float]],
                    ctx: asr_worker._RequestCancelCtx,
                ) -> tuple[str, float]:
                    # The runtime has submitted the decode and the blocker still owns the executor.
                    sid = ctx.session_id
                    if sid in queued and ctx.req_seq == 1:
                        queued_futures[sid] = future
                        if sid == "sess-drop":
                            future.add_done_callback(lambda _: dropped.set())
                        queued[sid].set()
                    return await_future(future, ctx)

                rt._await_future_with_cancel = observe_queued
                harness = _LiveServerHarness(rt)
                try:
                    # Start Task 1 occupying _cpu_executor
                    t1_res: dict[str, object] = {}
                    t1 = threading.Thread(
                        target=lambda: t1_res.update(
                            {
                                "resp": harness.request(
                                    "POST",
                                    "/transcribe_pcm?session_id=blocker&gen=0&req_seq=1&partial=true",
                                    body=pcm,
                                )
                            }
                        ),
                        daemon=True,
                    )
                    t1.start()
                    self.assertTrue(blocker_entered.wait(timeout=2.0))

                    # Case A: Queued task cancelled via POST /cancel in < 10ms while Task 1 is still blocked!
                    queued_cancel: dict[str, object] = {}

                    def _run_queued_a() -> None:
                        conn = http.client.HTTPConnection("127.0.0.1", harness.port, timeout=5.0)
                        conn.request(
                            "POST",
                            "/transcribe_pcm?session_id=sess-a&gen=1&req_seq=1&partial=true",
                            body=pcm,
                        )
                        resp = conn.getresponse()
                        queued_cancel["done_at"] = time.monotonic()
                        queued_cancel["status"] = resp.status
                        queued_cancel["json"] = json.loads(resp.read().decode("utf-8"))
                        conn.close()

                    ta = threading.Thread(target=_run_queued_a, daemon=True)
                    ta.start()
                    self.assertTrue(queued["sess-a"].wait(timeout=1.0), "sess-a did not enter the queue")

                    t_cancel = time.monotonic()
                    st_c, js_c = harness.request(
                        "POST",
                        "/cancel",
                        body=json.dumps({"session_id": "sess-a", "gen": 2}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(st_c, 200)
                    self.assertEqual(js_c["min_valid_gen"], 2)
                    ta.join(timeout=1.0)
                    self.assertFalse(ta.is_alive())
                    self.assertTrue(queued_futures["sess-a"].cancelled())
                    evict_ms_a = (float(queued_cancel["done_at"]) - t_cancel) * 1000.0  # type: ignore[arg-type]
                    self.assertLess(
                        evict_ms_a,
                        10.0,
                        f"POST /cancel queued task eviction took {evict_ms_a:.2f}ms >= 10ms",
                    )
                    self.assertEqual(
                        queued_cancel["json"],
                        {
                            "ok": False,
                            "cancelled": True,
                            "reason": "stale_or_cancelled",
                            "backend": "sherpa-onnx",
                        },
                    )

                    # Case B: Queued task superseded by newer `gen` in < 10ms!
                    queued_gen: dict[str, object] = {}

                    def _run_queued_b() -> None:
                        conn = http.client.HTTPConnection("127.0.0.1", harness.port, timeout=5.0)
                        conn.request(
                            "POST",
                            "/transcribe_pcm?session_id=sess-b&gen=0&req_seq=1&partial=true",
                            body=pcm,
                        )
                        resp = conn.getresponse()
                        queued_gen["done_at"] = time.monotonic()
                        queued_gen["json"] = json.loads(resp.read().decode("utf-8"))
                        conn.close()

                    tb = threading.Thread(target=_run_queued_b, daemon=True)
                    tb.start()
                    self.assertTrue(queued["sess-b"].wait(timeout=1.0), "sess-b did not enter the queue")

                    newer_gen_res: dict[str, object] = {}
                    t_newer_gen = time.monotonic()
                    tb_new = threading.Thread(
                        target=lambda: newer_gen_res.update(
                            {
                                "resp": harness.request(
                                    "POST",
                                    "/transcribe_pcm?session_id=sess-b&gen=1&partial=false",
                                    body=pcm,
                                )
                            }
                        ),
                        daemon=True,
                    )
                    tb_new.start()
                    tb.join(timeout=1.0)
                    self.assertFalse(tb.is_alive())
                    self.assertTrue(queued_futures["sess-b"].cancelled())
                    evict_ms_b = (float(queued_gen["done_at"]) - t_newer_gen) * 1000.0  # type: ignore[arg-type]
                    self.assertLess(
                        evict_ms_b,
                        10.0,
                        f"newer gen eviction took {evict_ms_b:.2f}ms >= 10ms",
                    )
                    self.assertTrue(queued_gen["json"]["cancelled"])  # type: ignore[index]

                    # Case C: Queued partial superseded by newer `req_seq` in < 10ms!
                    queued_seq: dict[str, object] = {}

                    def _run_queued_c() -> None:
                        conn = http.client.HTTPConnection("127.0.0.1", harness.port, timeout=5.0)
                        conn.request(
                            "POST",
                            "/transcribe_pcm?session_id=sess-c&gen=0&req_seq=1&partial=true",
                            body=pcm,
                        )
                        resp = conn.getresponse()
                        queued_seq["done_at"] = time.monotonic()
                        queued_seq["json"] = json.loads(resp.read().decode("utf-8"))
                        conn.close()

                    tc = threading.Thread(target=_run_queued_c, daemon=True)
                    tc.start()
                    self.assertTrue(queued["sess-c"].wait(timeout=1.0), "sess-c did not enter the queue")

                    newer_seq_res: dict[str, object] = {}
                    t_newer_seq = time.monotonic()
                    tc_new = threading.Thread(
                        target=lambda: newer_seq_res.update(
                            {
                                "resp": harness.request(
                                    "POST",
                                    "/transcribe_pcm?session_id=sess-c&gen=0&req_seq=2&partial=true",
                                    body=pcm,
                                )
                            }
                        ),
                        daemon=True,
                    )
                    tc_new.start()
                    tc.join(timeout=1.0)
                    self.assertFalse(tc.is_alive())
                    self.assertTrue(queued_futures["sess-c"].cancelled())
                    evict_ms_c = (float(queued_seq["done_at"]) - t_newer_seq) * 1000.0  # type: ignore[arg-type]
                    self.assertLess(
                        evict_ms_c,
                        10.0,
                        f"newer req_seq eviction took {evict_ms_c:.2f}ms >= 10ms",
                    )
                    self.assertTrue(queued_seq["json"]["cancelled"])  # type: ignore[index]

                    # Case D: Client TCP socket drops while queued -> skipped without running decode!
                    raw_req = (
                        f"POST /transcribe_pcm?session_id=sess-drop&gen=0&req_seq=1&partial=true HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{harness.port}\r\n"
                        f"Content-Length: {len(pcm)}\r\n\r\n"
                    ).encode("ascii") + pcm
                    with socket.create_connection(("127.0.0.1", harness.port), timeout=3.0) as raw_sock:
                        raw_sock.sendall(raw_req)
                        self.assertTrue(queued["sess-drop"].wait(timeout=1.0), "disconnect request never queued")
                    self.assertTrue(dropped.wait(timeout=1.0), "disconnect did not remove the queued future")
                    self.assertTrue(queued_futures["sess-drop"].cancelled())

                    # Release blocker: ONLY blocker (#1), sess-b gen=1 (#2), and sess-c req_seq=2 (#3) may decode!
                    release_blocker.set()
                    t1.join(timeout=2.0)
                    tb_new.join(timeout=2.0)
                    tc_new.join(timeout=2.0)

                    self.assertEqual(fake_sherpa.decode_calls, 3, f"tags={executed_tags}")
                    self.assertTrue(newer_gen_res["resp"][1]["ok"])  # type: ignore[index]
                    self.assertTrue(newer_seq_res["resp"][1]["ok"])  # type: ignore[index]
                finally:
                    release_blocker.set()
                    harness.close()

    def test_mid_stream_mlx_token_abort_and_bounded_1024_session_lru(self) -> None:
        token1_emitted = threading.Event()
        gen_closed = threading.Event()
        emitted_tokens = 0

        def _slow_stream_gen(
            _audio: object, _lang: str | None, stream: bool, _call_idx: int
        ) -> object:
            self.assertTrue(stream, "Phase A PCM decode must pass stream=True when supported")

            def _iter() -> Iterator[object]:
                nonlocal emitted_tokens
                try:
                    for idx in range(50):
                        emitted_tokens += 1
                        if idx == 0:
                            token1_emitted.set()
                        yield types.SimpleNamespace(text=f"tok{idx} ", is_final=False)
                        time.sleep(0.015)
                finally:
                    gen_closed.set()

            return _iter()

        mlx_model = _FakeMlxModel(generate_fn=_slow_stream_gen)
        pcm = _make_pcm16le(100)
        with mock.patch.object(asr_worker, "load_model", return_value=mlx_model), mock.patch.object(
            asr_worker, "_default_sherpa_onnx", None
        ):
            rt = asr_worker.AsrRuntime(
                model_path="mock-qwen3-asr",
                idle_unload_secs=0,
                streaming_backend="qwen3-asr",
                max_tracked_sessions=1024,
            )
            # Verify bounded 1024-session LRU evicts oldest entries cleanly
            for i in range(1100):
                rt.cancel_session(f"lru-sess-{i}", i + 1)
            self.assertEqual(len(rt._sessions), 1024)
            self.assertFalse(rt.is_cancelled("lru-sess-0", 0, None, True))
            self.assertTrue(rt.is_cancelled("lru-sess-1099", 1099, None, True))

            harness = _LiveServerHarness(rt)
            try:
                out_holder: dict[str, object] = {}
                th = threading.Thread(
                    target=lambda: out_holder.update(
                        {
                            "resp": harness.request(
                                "POST",
                                "/transcribe_pcm?session_id=mlx-live&gen=3&req_seq=1&partial=true",
                                body=pcm,
                            )
                        }
                    ),
                    daemon=True,
                )
                th.start()
                self.assertTrue(token1_emitted.wait(timeout=2.0))

                # Cancel via query parameters on POST /cancel mid-generation
                st, js = harness.request("POST", "/cancel?session_id=mlx-live&gen=4")
                self.assertEqual(st, 200)
                self.assertEqual(js["min_valid_gen"], 4)

                th.join(timeout=1.0)
                self.assertFalse(th.is_alive())
                self.assertTrue(
                    gen_closed.wait(timeout=0.5),
                    "streaming generator must be closed on abort",
                )
                self.assertLess(emitted_tokens, 5, f"expected early token abort, got {emitted_tokens}")
                resp_st, resp_js = out_holder["resp"]  # type: ignore[misc]
                self.assertEqual(resp_st, 200)
                self.assertTrue(resp_js["cancelled"])
                self.assertEqual(resp_js["backend"], "qwen3-asr")
            finally:
                harness.close()

    def test_phase_b_sherpa_selection_cpu_isolation_idle_unload_and_fallback(self) -> None:
        mlx_entered = threading.Event()
        mlx_release = threading.Event()

        def _mlx_gen(
            audio: object, _lang: str | None, stream: bool, call_idx: int
        ) -> object:
            if isinstance(audio, str):
                mlx_entered.set()
                mlx_release.wait(timeout=3.0)
                return types.SimpleNamespace(text="batch-qwen3-ok", segments=[])
            if stream:
                def _g() -> Iterator[object]:
                    yield types.SimpleNamespace(text=f"mlx-stream-{call_idx}", is_final=False)
                return _g()
            return types.SimpleNamespace(text=f"mlx-pcm-{call_idx}", segments=[])

        fake_sherpa = _FakeSherpaModule()
        mlx_model = _FakeMlxModel(generate_fn=_mlx_gen)
        pcm = _make_pcm16le(120)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sv_dir = self._make_sensevoice_dir(tmp_path)
            wav_path = tmp_path / "sample.wav"
            _write_tiny_wav(wav_path)

            with mock.patch.object(asr_worker, "load_model", return_value=mlx_model):
                rt = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr",
                    idle_unload_secs=1,
                    idle_check_interval=0.05,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    streaming_threads=4,
                    sherpa_module=fake_sherpa,
                )
                harness = _LiveServerHarness(rt)
                try:
                    # 1. Health before any request: Phase B selected, lazily unloaded
                    st, h0 = harness.request("GET", "/health")
                    self.assertEqual(st, 200)
                    self.assertEqual(h0["streaming_backend"], "sherpa-onnx")
                    self.assertIs(h0["streaming_loaded"], False)
                    self.assertIs(h0["loaded"], False)

                    # 2. Occupy _mlx_executor with a slow batch POST /transcribe call,
                    #    and prove Phase B /transcribe_pcm runs concurrently on _cpu_executor with 0 contention!
                    batch_holder: dict[str, object] = {}
                    tb = threading.Thread(
                        target=lambda: batch_holder.update(
                            {
                                "resp": harness.request(
                                    "POST",
                                    "/transcribe",
                                    body=json.dumps({"audio_path": str(wav_path)}).encode("utf-8"),
                                    headers={"Content-Type": "application/json"},
                                )
                            }
                        ),
                        daemon=True,
                    )
                    tb.start()
                    self.assertTrue(mlx_entered.wait(timeout=2.0))

                    t_pcm = time.monotonic()
                    for alias in ("auto", "sherpa-onnx", "sherpa", "sensevoice", "sense-voice"):
                        st_p, js_p = harness.request(
                            "POST",
                            f"/transcribe_pcm?model={alias}&partial=true",
                            body=pcm,
                        )
                        self.assertEqual(st_p, 200)
                        self.assertTrue(js_p["ok"])
                        self.assertEqual(js_p["backend"], "sherpa-onnx")
                    pcm_wall_ms = (time.monotonic() - t_pcm) * 1000.0
                    self.assertLess(
                        pcm_wall_ms,
                        400.0,
                        "Phase B CPU executor must not block behind busy MLX executor",
                    )
                    self.assertTrue(
                        all(t.startswith("cpu-asr-worker") for t in fake_sherpa.decode_threads),
                        f"expected cpu-asr-worker thread, got {fake_sherpa.decode_threads}",
                    )

                    _, h_loaded = harness.request("GET", "/health")
                    self.assertIs(h_loaded["streaming_loaded"], True)

                    # Release batch MLX call
                    mlx_release.set()
                    tb.join(timeout=2.0)
                    self.assertEqual(batch_holder["resp"][1]["text"], "batch-qwen3-ok")  # type: ignore[index]

                    # 3. Explicit ?model=qwen3-asr and ?model=mlx force Phase A MLX
                    for mlx_alias in ("qwen3-asr", "mlx"):
                        st_m, js_m = harness.request(
                            "POST",
                            f"/transcribe_pcm?model={mlx_alias}&partial=false",
                            body=pcm,
                        )
                        self.assertEqual(st_m, 200)
                        self.assertEqual(js_m["backend"], "qwen3-asr")
                        self.assertTrue(str(js_m["text"]).startswith("mlx-stream-"))

                    # 4. Wait >1s for idle_unload_secs=1 watchdog -> both streaming_loaded and loaded drop to False!
                    deadline = time.monotonic() + 2.5
                    while time.monotonic() < deadline:
                        _, h_idle = harness.request("GET", "/health")
                        if not h_idle["streaming_loaded"] and not h_idle["loaded"]:
                            break
                        time.sleep(0.05)
                    self.assertIs(h_idle["streaming_loaded"], False)
                    self.assertIs(h_idle["loaded"], False)
                finally:
                    mlx_release.set()
                    harness.close()

            # 5. Graceful fallback when sherpa_onnx missing, dir unset, or lazy load fails
            with mock.patch.object(asr_worker, "load_model", return_value=_FakeMlxModel()):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rt_missing_dir = asr_worker.AsrRuntime(
                        model_path="mock-qwen3-asr",
                        idle_unload_secs=0,
                        streaming_backend="auto",
                        streaming_model_dir="",
                        sherpa_module=fake_sherpa,
                    )
                try:
                    self.assertIn("warning:", buf.getvalue())
                    self.assertEqual(rt_missing_dir.status()["streaming_backend"], "qwen3-asr")
                finally:
                    rt_missing_dir.shutdown()

                broken_sherpa = _FakeSherpaModule(fail_on_load=True)
                rt_broken = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr",
                    idle_unload_secs=0,
                    streaming_backend="sherpa-onnx",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=broken_sherpa,
                )
                try:
                    self.assertEqual(rt_broken.status()["streaming_backend"], "sherpa-onnx")
                    buf_broken = io.StringIO()
                    with mock.patch("sys.stdout", buf_broken):
                        res_fallback = rt_broken.transcribe_pcm(pcm, model="auto")
                    self.assertIn("warning:", buf_broken.getvalue())
                    self.assertTrue(res_fallback["ok"])
                    self.assertEqual(res_fallback["backend"], "qwen3-asr")
                    self.assertEqual(rt_broken.status()["streaming_backend"], "qwen3-asr")
                finally:
                    rt_broken.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
