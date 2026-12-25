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
TTS_WORKER_PATH = REPO_ROOT / "workers" / "tts_worker.py"


def _load_worker_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


asr_worker = _load_worker_module("asr_worker_under_test", WORKER_PATH)
tts_worker = _load_worker_module("tts_worker_under_test", TTS_WORKER_PATH)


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
        self.accepted_waveform: object = None
        self.result = types.SimpleNamespace(text=text)

    def accept_waveform(self, sample_rate: int, samples: object) -> None:
        self.accepted_sr = sample_rate
        self.accepted_samples = len(samples)  # type: ignore[arg-type]
        self.accepted_waveform = samples


class _FakeSherpaModule:
    def __init__(
        self,
        decode_fn: object | None = None,
        fail_on_load: bool = False,
        fail_on_vad_load: bool = False,
    ) -> None:
        self.load_calls = 0
        self.decode_calls = 0
        self.decode_threads: list[str] = []
        self.load_kwargs_history: list[dict[str, object]] = []
        self.last_load_kwargs: dict[str, object] = {}
        self.accepted_sample_counts: list[int] = []
        self.accepted_waveforms: list[object] = []
        self.vad_init_calls = 0
        self._decode_fn = decode_fn
        self._fail_on_load = fail_on_load
        self._fail_on_vad_load = fail_on_vad_load
        outer = self

        class OfflineRecognizer:
            @staticmethod
            def from_sense_voice(**kwargs: object) -> object:
                outer.load_calls += 1
                kw = dict(kwargs)
                outer.last_load_kwargs = kw
                outer.load_kwargs_history.append(kw)
                if outer._fail_on_load:
                    raise RuntimeError("corrupt sensevoice onnx header")
                lang_tag = str(kw.get("language", ""))

                class _Rec:
                    def create_stream(self) -> _FakeSherpaStream:
                        return _FakeSherpaStream("")

                    def decode_stream(self, stream: _FakeSherpaStream) -> None:
                        outer.decode_calls += 1
                        outer.decode_threads.append(threading.current_thread().name)
                        outer.accepted_sample_counts.append(stream.accepted_samples)
                        outer.accepted_waveforms.append(stream.accepted_waveform)
                        if callable(outer._decode_fn):
                            text = str(outer._decode_fn(outer.decode_calls))
                        else:
                            text = f"sherpa-{lang_tag or 'empty'}-{outer.decode_calls}"
                        stream.result = types.SimpleNamespace(text=text)

                return _Rec()

        class SileroVadModelConfig:
            def __init__(self) -> None:
                self.model = ""
                self.threshold = 0.5
                self.min_silence_duration = 0.5
                self.min_speech_duration = 0.25
                self.window_size = 512
                self.max_speech_duration = 20.0

        class VadModelConfig:
            def __init__(self) -> None:
                self.silero_vad = SileroVadModelConfig()
                self.sample_rate = 16000
                self.num_threads = 1
                self.provider = "cpu"
                self.debug = False

        class VoiceActivityDetector:
            def __init__(
                self, config: VadModelConfig, buffer_size_in_seconds: float = 60.0
            ) -> None:
                outer.vad_init_calls += 1
                if outer._fail_on_vad_load:
                    raise RuntimeError("corrupt silero vad onnx")
                self.config = config
                self.buffer_size = buffer_size_in_seconds
                self._speech = False
                self._segments: list[object] = []

            def accept_waveform(self, samples: object) -> None:
                arr = samples
                peak = max((abs(float(x)) for x in arr), default=0.0)  # type: ignore[union-attr]
                was_speech = self._speech
                self._speech = peak > 0.02
                if was_speech and not self._speech:
                    self._segments.append(object())

            def is_speech_detected(self) -> bool:
                return self._speech

            def empty(self) -> bool:
                return len(self._segments) == 0

            def pop(self) -> None:
                if self._segments:
                    self._segments.pop(0)

            def reset(self) -> None:
                self._speech = False
                self._segments.clear()

        self.OfflineRecognizer = OfflineRecognizer
        self.VadModelConfig = VadModelConfig
        self.VoiceActivityDetector = VoiceActivityDetector


class _FakeMlxModel:
    def __init__(self, generate_fn: object | None = None) -> None:
        self.calls = 0
        self.threads: list[str] = []
        self.audio_lengths: list[int] = []
        self.languages: list[str | None] = []
        self._generate_fn = generate_fn

    def generate(
        self,
        audio: object,
        language: str | None = None,
        stream: bool = False,
    ) -> object:
        self.calls += 1
        self.threads.append(threading.current_thread().name)
        self.languages.append(language)
        if hasattr(audio, "__len__") and not isinstance(audio, str):
            self.audio_lengths.append(len(audio))  # type: ignore[arg-type]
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
                triggered_at: dict[str, float] = {}
                completed_at: dict[str, float] = {}
                cancel_session = rt.cancel_session
                record_and_check_stale = rt._record_and_check_stale
                await_future = rt._await_future_with_cancel

                # Include lock contention and the queued handler's wakeup, but not
                # client thread scheduling or HTTP transit on either connection.
                def observe_cancel(session_id: str, gen: int | None) -> int:
                    triggered_at[session_id] = time.monotonic()
                    return cancel_session(session_id, gen)

                def observe_supersession(
                    session_id: str | None, gen: int | None, req_seq: int | None, partial: bool
                ) -> bool:
                    if session_id is not None and session_id in queued_futures:
                        triggered_at[session_id] = time.monotonic()
                    return record_and_check_stale(session_id, gen, req_seq, partial)

                def observe_queued(
                    future: Future[tuple[str, float]],
                    ctx: asr_worker._RequestCancelCtx,
                ) -> tuple[str, float]:
                    # The runtime has submitted the decode and the blocker still owns the executor.
                    sid = ctx.session_id
                    if sid in queued and ctx.req_seq == 1:
                        queued_futures[sid] = future

                        def on_done(_: Future[tuple[str, float]]) -> None:
                            completed_at[sid] = time.monotonic()
                            if sid == "sess-drop":
                                dropped.set()

                        future.add_done_callback(on_done)
                        queued[sid].set()
                    return await_future(future, ctx)

                rt.cancel_session = observe_cancel
                rt._record_and_check_stale = observe_supersession
                rt._await_future_with_cancel = observe_queued
                harness = _LiveServerHarness(rt)
                responses: dict[str, tuple[int, dict[str, object]]] = {}

                def start_queued(sid: str, gen: int) -> threading.Thread:
                    def request() -> None:
                        responses[sid] = harness.request(
                            "POST",
                            f"/transcribe_pcm?session_id={sid}&gen={gen}&req_seq=1&partial=true",
                            body=pcm,
                            timeout=5.0,
                        )

                    thread = threading.Thread(target=request, daemon=True)
                    thread.start()
                    self.assertTrue(queued[sid].wait(timeout=1.0), f"{sid} did not enter the queue")
                    return thread

                def assert_evicted(sid: str, thread: threading.Thread, trigger: str) -> None:
                    thread.join(timeout=1.0)
                    self.assertFalse(thread.is_alive())
                    self.assertTrue(queued_futures[sid].cancelled())
                    evict_ms = (completed_at[sid] - triggered_at[sid]) * 1000.0
                    self.assertGreaterEqual(evict_ms, 0.0, f"{sid} cancelled before {trigger}")
                    self.assertLess(evict_ms, 10.0, f"{trigger} eviction took {evict_ms:.2f}ms >= 10ms")
                    status, data = responses[sid]
                    self.assertEqual(status, 200)
                    self.assertEqual(
                        data,
                        {
                            "ok": False,
                            "cancelled": True,
                            "reason": "stale_or_cancelled",
                            "backend": "sherpa-onnx",
                        },
                    )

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

                    ta = start_queued("sess-a", gen=1)
                    st_c, js_c = harness.request(
                        "POST",
                        "/cancel",
                        body=json.dumps({"session_id": "sess-a", "gen": 2}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(st_c, 200)
                    self.assertEqual(js_c["min_valid_gen"], 2)
                    assert_evicted("sess-a", ta, "POST /cancel")

                    tb = start_queued("sess-b", gen=0)
                    newer_gen_res: dict[str, object] = {}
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
                    assert_evicted("sess-b", tb, "newer gen")

                    tc = start_queued("sess-c", gen=0)
                    newer_seq_res: dict[str, object] = {}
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
                    assert_evicted("sess-c", tc, "newer req_seq")

                    # A client disconnect also cancels the queued task without decoding.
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

                    # Release blocker: ONLY blocker (#1) and sess-c req_seq=2 (#2) decode on Sherpa CPU,
                    # while sess-b gen=1 partial=false automatically upgrades to Tier-2 Qwen3-ASR on MLX!
                    release_blocker.set()
                    t1.join(timeout=2.0)
                    tb_new.join(timeout=2.0)
                    tc_new.join(timeout=2.0)

                    self.assertEqual(fake_sherpa.decode_calls, 2, f"tags={executed_tags}")
                    self.assertEqual(mlx_model.calls, 1)
                    self.assertTrue(newer_gen_res["resp"][1]["ok"])  # type: ignore[index]
                    self.assertEqual(newer_gen_res["resp"][1]["backend"], "qwen3-asr")  # type: ignore[index]
                    self.assertTrue(newer_seq_res["resp"][1]["ok"])  # type: ignore[index]
                    self.assertEqual(newer_seq_res["resp"][1]["backend"], "sherpa-onnx")  # type: ignore[index]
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
                        res_fallback = rt_broken.transcribe_pcm(
                            pcm, partial=True, model="auto"
                        )
                    self.assertIn("warning:", buf_broken.getvalue())
                    self.assertTrue(res_fallback["ok"])
                    self.assertEqual(res_fallback["backend"], "qwen3-asr")
                    self.assertEqual(rt_broken.status()["streaming_backend"], "qwen3-asr")
                finally:
                    rt_broken.shutdown()

    def test_sherpa_honors_per_request_language_and_caches_recognizers(self) -> None:
        fake_sherpa = _FakeSherpaModule()
        mlx_model = _FakeMlxModel()
        pcm = _make_pcm16le(120)

        with tempfile.TemporaryDirectory() as tmp:
            sv_dir = self._make_sensevoice_dir(Path(tmp))
            with mock.patch.object(asr_worker, "load_model", return_value=mlx_model):
                rt = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr",
                    idle_unload_secs=0,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=fake_sherpa,
                    total_mem_bytes=128 * 1024**3,
                    is_apple_silicon=True,
                )
                harness = _LiveServerHarness(rt)
                try:
                    cases = [
                        ("zh-CN", "zh"),
                        ("zh", "zh"),  # cached hit -> no extra load
                        ("en-US", "en"),
                        ("Japanese", "ja"),
                        ("ko-KR", "ko"),
                        ("yue", "yue"),
                        ("auto", "auto"),
                    ]
                    for raw_lang, expected_code in cases:
                        st, js = harness.request(
                            "POST",
                            f"/transcribe_pcm?language={raw_lang}&partial=true&model=auto",
                            body=pcm,
                        )
                        self.assertEqual(st, 200)
                        self.assertTrue(js["ok"])
                        self.assertEqual(js["backend"], "sherpa-onnx")
                        self.assertTrue(
                            str(js["text"]).startswith(f"sherpa-{expected_code}-"),
                            f"raw_lang={raw_lang} -> got {js['text']!r}",
                        )

                    loaded_langs = [
                        kw["language"] for kw in fake_sherpa.load_kwargs_history
                    ]
                    self.assertEqual(
                        loaded_langs,
                        ["zh", "en", "ja", "ko", "yue", "auto"],
                        "must honor per-request normalized language without hardcoding empty string",
                    )

                    st_u, _ = harness.request("POST", "/unload")
                    self.assertEqual(st_u, 200)
                    self.assertIs(rt.status()["streaming_loaded"], False)
                finally:
                    harness.close()

    def test_two_tier_partial_vs_final_routing_and_mlx_fallback_to_sensevoice(self) -> None:
        fake_sherpa = _FakeSherpaModule(decode_fn=lambda idx: f"fast-partial-gold-{idx}")
        mlx_model = _FakeMlxModel(
            generate_fn=lambda _a, lang, _s, idx: types.SimpleNamespace(
                text=f"flagship-final-code-{lang}-{idx}", segments=[]
            )
        )
        pcm = _make_pcm16le(300)

        with tempfile.TemporaryDirectory() as tmp:
            sv_dir = self._make_sensevoice_dir(Path(tmp))

            # 1. Normal Two-Tier: partial=true -> SenseVoice CPU; partial=false -> Qwen3-ASR Metal
            with mock.patch.object(asr_worker, "load_model", return_value=mlx_model):
                rt = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr-1.7b",
                    idle_unload_secs=0,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=fake_sherpa,
                )
                harness = _LiveServerHarness(rt)
                try:
                    st_p, js_p = harness.request(
                        "POST",
                        "/transcribe_pcm?language=en&partial=true&model=auto",
                        body=pcm,
                    )
                    self.assertEqual(st_p, 200)
                    self.assertEqual(js_p["backend"], "sherpa-onnx")
                    self.assertEqual(js_p["text"], "fast-partial-gold-1")
                    self.assertEqual(mlx_model.calls, 0)

                    st_f, js_f = harness.request(
                        "POST",
                        "/transcribe_pcm?language=en&partial=false&model=auto",
                        body=pcm,
                    )
                    self.assertEqual(st_f, 200)
                    self.assertEqual(js_f["backend"], "qwen3-asr")
                    self.assertEqual(js_f["text"], "flagship-final-code-English-1")
                    self.assertEqual(mlx_model.calls, 1)
                finally:
                    harness.close()

            # 2. Fallback when MLX Qwen3-ASR is unavailable (load_model=None) or fails to load
            with mock.patch.object(asr_worker, "load_model", None):
                rt_no_mlx = asr_worker.AsrRuntime(
                    model_path="",
                    idle_unload_secs=0,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=fake_sherpa,
                )
                try:
                    res_final = rt_no_mlx.transcribe_pcm(
                        pcm, language="zh", partial=False, model="auto"
                    )
                    self.assertTrue(res_final["ok"])
                    self.assertEqual(res_final["backend"], "sherpa-onnx")
                finally:
                    rt_no_mlx.shutdown()

            with mock.patch.object(
                asr_worker,
                "load_model",
                side_effect=RuntimeError("missing qwen3-asr weights"),
            ):
                rt_broken_mlx = asr_worker.AsrRuntime(
                    model_path="broken-qwen3-asr",
                    idle_unload_secs=0,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=fake_sherpa,
                )
                try:
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        res_fb = rt_broken_mlx.transcribe_pcm(
                            pcm, language="en", partial=False, model="auto"
                        )
                    self.assertIn("falling back to Phase B sherpa-onnx", buf.getvalue())
                    self.assertTrue(res_fb["ok"])
                    self.assertEqual(res_fb["backend"], "sherpa-onnx")
                finally:
                    rt_broken_mlx.shutdown()

    def test_bounded_10s_sliding_partial_window_for_sherpa_and_qwen3_asr(self) -> None:
        fake_sherpa = _FakeSherpaModule()
        mlx_model = _FakeMlxModel()

        # Build 25 seconds @ 16kHz (400,000 samples): first 15s = amplitude 1000, last 10s = amplitude 8000
        head_15s = struct.pack(f"<{16000 * 15}h", *([1000] * (16000 * 15)))
        tail_10s = struct.pack(f"<{16000 * 10}h", *([8000] * (16000 * 10)))
        pcm_25s = head_15s + tail_10s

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
                try:
                    # 1. Tier-1 Sherpa partial=True gets strictly <= 160,000 tail samples
                    res_p = rt.transcribe_pcm(
                        pcm_25s, sample_rate=16000, partial=True, model="auto"
                    )
                    self.assertTrue(res_p["ok"])
                    self.assertEqual(res_p["backend"], "sherpa-onnx")
                    self.assertEqual(res_p["audio_ms"], 25000)
                    self.assertEqual(fake_sherpa.accepted_sample_counts[-1], 160_000)
                    wf = fake_sherpa.accepted_waveforms[-1]
                    self.assertAlmostEqual(float(wf[0]), 8000.0 / 32768.0, places=3)  # type: ignore[index]

                    # 2. Tier-2 Qwen3-ASR partial=False gets full 400,000 samples (25.0s)
                    res_f = rt.transcribe_pcm(
                        pcm_25s, sample_rate=16000, partial=False, model="auto"
                    )
                    self.assertTrue(res_f["ok"])
                    self.assertEqual(res_f["backend"], "qwen3-asr")
                    self.assertEqual(mlx_model.audio_lengths[-1], 400_000)
                finally:
                    rt.shutdown()

                # 3. When Sherpa is unconfigured, Qwen3-ASR partial=True is ALSO bounded to <= 160,000 samples
                rt_mlx_only = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr",
                    idle_unload_secs=0,
                    streaming_backend="qwen3-asr",
                )
                try:
                    res_mp = rt_mlx_only.transcribe_pcm(
                        pcm_25s, sample_rate=16000, partial=True, model="auto"
                    )
                    self.assertTrue(res_mp["ok"])
                    self.assertEqual(res_mp["backend"], "qwen3-asr")
                    self.assertEqual(mlx_model.audio_lengths[-1], 160_000)
                finally:
                    rt_mlx_only.shutdown()

    def test_silero_vad_endpoint_and_64gib_smart_residency(self) -> None:
        # 1. Verify 64 GiB+ Apple Silicon smart idle residency resolution
        self.assertEqual(
            asr_worker.resolve_effective_idle_unload_secs(
                600, total_mem_bytes=64 * 1024**3, is_apple_silicon=True
            ),
            0,
        )
        self.assertEqual(
            asr_worker.resolve_effective_idle_unload_secs(
                180, total_mem_bytes=128 * 1024**3, is_apple_silicon=True
            ),
            180,
        )
        self.assertEqual(
            asr_worker.resolve_effective_idle_unload_secs(
                600, total_mem_bytes=32 * 1024**3, is_apple_silicon=True
            ),
            600,
        )
        self.assertEqual(
            asr_worker.resolve_effective_idle_unload_secs(
                600, total_mem_bytes=128 * 1024**3, is_apple_silicon=False
            ),
            600,
        )

        # 2. Silero VAD detection alongside SenseVoice + automatic fallback
        fake_sherpa = _FakeSherpaModule()
        with tempfile.TemporaryDirectory() as tmp:
            sv_dir = self._make_sensevoice_dir(Path(tmp))
            (sv_dir / "silero_vad.onnx").write_bytes(b"FAKE-SILERO-VAD")
            with mock.patch.object(asr_worker, "load_model", return_value=_FakeMlxModel()):
                rt = asr_worker.AsrRuntime(
                    model_path="mock-qwen3-asr",
                    idle_unload_secs=600,
                    streaming_backend="auto",
                    streaming_model_dir=str(sv_dir),
                    sherpa_module=fake_sherpa,
                    total_mem_bytes=64 * 1024**3,
                    is_apple_silicon=True,
                )
                harness = _LiveServerHarness(rt)
                try:
                    st_h, h = harness.request("GET", "/health")
                    self.assertEqual(st_h, 200)
                    self.assertEqual(h["idle_unload_secs"], 0)
                    self.assertEqual(h["vad_backend"], "silero-vad")

                    # 20ms silence (0) + 40ms speech (6000) -> [False, True, True]
                    silence_20ms = struct.pack("<320h", *([0] * 320))
                    speech_40ms = struct.pack("<640h", *([6000] * 640))
                    st_v, v = harness.request(
                        "POST",
                        "/vad?session_id=vad-s1&sample_rate=16000&silence_end_ms=400",
                        body=silence_20ms + speech_40ms,
                    )
                    self.assertEqual(st_v, 200)
                    self.assertEqual(v["backend"], "silero-vad")
                    self.assertEqual(v["frames"], [False, True, True])
                finally:
                    harness.close()


class TtsWorkerStreamingAndResidencyTests(unittest.TestCase):
    def test_sentence_splitting_preserves_decimals_versions_quotes_and_clauses(self) -> None:
        raw = (
            "Welcome to Mira v0.5.0! First-chunk latency is 0.25s. "
            "今天天气真好！他说：“太棒了！”\n下一行测试？"
        )
        parts = tts_worker.split_tts_sentences(raw)
        self.assertEqual(
            parts,
            [
                "Welcome to Mira v0.5.0!",
                "First-chunk latency is 0.25s.",
                "今天天气真好！",
                "他说：“太棒了！”",
                "下一行测试？",
            ],
        )
        long_clause = ("这是一段没有句号的超长从句内容用于验证逗号与分号切分，" * 5).strip("，")
        split_clauses = tts_worker.split_tts_sentences(long_clause)
        self.assertGreater(len(split_clauses), 1)
        self.assertTrue(all(len(c) <= 120 for c in split_clauses))

    def test_streaming_wav_header_sentence_pipelining_moss_stream_and_peak_safe_gain(self) -> None:
        hdr = tts_worker.build_streaming_wav_header()
        self.assertEqual(len(hdr), 44)
        (
            riff,
            riff_size,
            wave_tag,
            fmt_tag,
            fmt_len,
            fmt_code,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits,
            data_tag,
            data_size,
        ) = struct.unpack("<4sI4s4sIHHIIHH4sI", hdr)
        self.assertEqual(riff, b"RIFF")
        self.assertEqual(riff_size, 0xFFFFFFFF)
        self.assertEqual(wave_tag, b"WAVE")
        self.assertEqual(fmt_tag, b"fmt ")
        self.assertEqual(fmt_len, 16)
        self.assertEqual(fmt_code, 1)
        self.assertEqual(channels, 1)
        self.assertEqual(sample_rate, 24000)
        self.assertEqual(byte_rate, 48000)
        self.assertEqual(block_align, 2)
        self.assertEqual(bits, 16)
        self.assertEqual(data_tag, b"data")
        self.assertEqual(data_size, 0xFFFFFFFF)

        # Live loopback HTTP streaming test: verify Sentence 1 streams over TCP while Sentence 2 blocks!
        s1_emitted = threading.Event()
        allow_s2 = threading.Event()
        seen_calls: list[tuple[str, bool]] = []

        class _FakeStreamingModel:
            sample_rate = 24000

            def generate_custom_voice(
                self,
                text: str,
                speaker: str = "Vivian",
                stream: bool = False,
                streaming_interval: float = 2.0,
                **_kwargs: object,
            ) -> Iterator[object]:
                seen_calls.append((text, stream))
                self.sample_rate = 24000
                assert stream is True
                assert streaming_interval <= 0.30
                if "第二句" in text:
                    allow_s2.wait(timeout=3.0)
                # Deliberately include a 1.8x hot transient spike to verify peak-safe gain clamping!
                arr = [0.2] * 1200 + [1.8, -1.8] + [0.2] * 1198
                yield types.SimpleNamespace(audio=arr, sample_rate=24000)
                if "第一句" in text:
                    s1_emitted.set()

        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "custom-model"
            custom_dir.mkdir()
            with mock.patch.object(
                tts_worker, "load_model", return_value=_FakeStreamingModel()
            ):
                rt = tts_worker.TtsRuntime(
                    clone_model_dir="",
                    custom_voice_model_dir=str(custom_dir),
                    idle_unload_secs=600,
                    total_mem_bytes=64 * 1024**3,
                    is_apple_silicon=True,
                )
                self.assertEqual(rt.idle_unload_secs, 0)
                server = tts_worker.ThreadingHTTPServer(
                    ("127.0.0.1", 0), tts_worker.make_handler(rt)
                )
                server.daemon_threads = True
                port = int(server.server_address[1])
                th = threading.Thread(target=server.serve_forever, daemon=True)
                th.start()
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                    body = json.dumps(
                        {
                            "text": "第一句立即流式输出。第二句后台流水线生成！",
                            "mode": "custom",
                            "speaker": "Vivian",
                            "loudnorm": True,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    conn.request(
                        "POST",
                        "/synthesize_stream",
                        body=body,
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.getheader("Content-Type"), "audio/wav")

                    # Read 44-byte WAV header + Sentence 1 PCM BEFORE releasing Sentence 2!
                    first_bytes = resp.read(44 + 4800)
                    self.assertEqual(len(first_bytes), 44 + 4800)
                    self.assertEqual(first_bytes[:4], b"RIFF")
                    self.assertEqual(
                        struct.unpack("<I", first_bytes[4:8])[0], 0xFFFFFFFF
                    )
                    self.assertEqual(
                        struct.unpack("<I", first_bytes[40:44])[0], 0xFFFFFFFF
                    )

                    # Release Sentence 2 and drain rest of stream
                    allow_s2.set()
                    rest_bytes = resp.read()
                    conn.close()

                    full_pcm = first_bytes[44:] + rest_bytes
                    self.assertEqual(len(full_pcm), 2 * 2400 * 2)  # 2 sentences * 2400 samples * 2 bytes
                    samples = struct.unpack(f"<{len(full_pcm) // 2}h", full_pcm)
                    max_abs = max(abs(s) for s in samples)
                    # Peak-safe ceiling (~0.891 * 32767 = ~29203) guarantees zero hard-clipping even on 1.8x spikes!
                    self.assertLess(max_abs, 30500)
                    self.assertGreater(max_abs, 10000)
                    self.assertEqual(
                        seen_calls,
                        [
                            ("第一句立即流式输出。", True),
                            ("第二句后台流水线生成！", True),
                        ],
                    )
                finally:
                    allow_s2.set()
                    server.shutdown()
                    server.server_close()
                    th.join(timeout=2.0)
                    rt.shutdown()

    def test_two_model_residency_moss_stream_48k_resample_and_ref_cache_survival(self) -> None:
        moss_encode_calls = 0
        moss_stream_flags: list[bool] = []

        class _FakeCloneModel:
            sample_rate = 24000

            def __init__(self) -> None:
                self._icl_cache: dict[object, object] = {}

            def generate(
                self,
                text: str,
                ref_audio: object = None,
                ref_text: str = "",
                stream: bool = False,
                **_kwargs: object,
            ) -> Iterator[object]:
                self._icl_cache[(ref_text, "fp")] = ("cached_codes", "cached_ids")
                yield types.SimpleNamespace(audio=[0.15] * 480, sample_rate=24000)

        class _FakeMossModel:
            sample_rate = 48000
            config = types.SimpleNamespace(model_type="moss_tts")

            def encode_reference_audio(self, _path: str) -> object:
                nonlocal moss_encode_calls
                moss_encode_calls += 1
                return types.SimpleNamespace(shape=(1, 8, 50))

            def generate(
                self,
                text: str,
                prompt_audio_codes: object = None,
                stream: bool = False,
                **_kwargs: object,
            ) -> Iterator[object]:
                moss_stream_flags.append(stream)
                assert prompt_audio_codes is not None
                # Emit odd-length 48kHz chunks (481 + 479 = 960 @ 48kHz -> 480 samples @ 24kHz)
                yield types.SimpleNamespace(audio=[0.25] * 481, sample_rate=48000)
                yield types.SimpleNamespace(audio=[0.25] * 479, sample_rate=48000)

        class _FakeCustomModel:
            sample_rate = 24000

            def generate_custom_voice(
                self, text: str, speaker: str = "Vivian", **_kwargs: object
            ) -> Iterator[object]:
                yield types.SimpleNamespace(audio=[0.18] * 480, sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clone_dir = root / "clone"
            moss_dir = root / "moss"
            custom_dir = root / "custom"
            for d in (clone_dir, moss_dir, custom_dir):
                d.mkdir()
            ref_wav = root / "ref.wav"
            _write_tiny_wav(ref_wav, sample_rate=24000)

            def _fake_load(model_path: str) -> object:
                if model_path == str(clone_dir):
                    return _FakeCloneModel()
                if model_path == str(moss_dir):
                    return _FakeMossModel()
                return _FakeCustomModel()

            with mock.patch.object(tts_worker, "load_model", side_effect=_fake_load):
                rt = tts_worker.TtsRuntime(
                    clone_model_dir=str(clone_dir),
                    custom_voice_model_dir=str(custom_dir),
                    moss_model_dir=str(moss_dir),
                    idle_unload_secs=600,
                    total_mem_bytes=64 * 1024**3,
                    is_apple_silicon=True,
                )
                try:
                    self.assertEqual(rt.max_loaded_models, 2)

                    # 1. Stream clone -> loads clone, populates _qwen_icl_cache
                    b_clone = b"".join(
                        rt.synthesize_stream(
                            {
                                "text": "克隆测试。",
                                "mode": "clone",
                                "ref_audio": str(ref_wav),
                                "ref_text": "参考文本",
                            }
                        )
                    )
                    self.assertEqual(len(b_clone), 44 + 480 * 2)

                    # 2. Stream moss -> loads moss with stream=True, holds BOTH clone & moss in RAM!
                    b_moss = b"".join(
                        rt.synthesize_stream(
                            {
                                "text": "MOSS流式测试。",
                                "mode": "moss",
                                "ref_audio": str(ref_wav),
                            }
                        )
                    )
                    # 960 samples @ 48kHz resampled cleanly to 480 samples @ 24kHz = 960 bytes PCM
                    self.assertEqual(len(b_moss), 44 + 480 * 2)
                    self.assertEqual(moss_stream_flags, [True])
                    self.assertEqual(moss_encode_calls, 1)
                    self.assertEqual(set(rt.status()["loaded_modes"]), {"clone", "moss"})

                    # 3. Switch to 3rd mode custom -> evicts LRU clone, keeps moss, AND preserves BOTH ref caches!
                    b_custom = b"".join(
                        rt.synthesize_stream(
                            {"text": "内置音色。", "mode": "custom", "speaker": "Vivian"}
                        )
                    )
                    self.assertEqual(len(b_custom), 44 + 480 * 2)
                    self.assertEqual(set(rt.status()["loaded_modes"]), {"moss", "custom"})
                    self.assertEqual(len(rt._moss_ref_cache), 1)
                    self.assertEqual(len(rt._qwen_icl_cache), 1)

                    # Re-run moss -> hits surviving _moss_ref_cache (zero re-encode!)
                    _ = b"".join(
                        rt.synthesize_stream(
                            {
                                "text": "再次使用MOSS。",
                                "mode": "moss",
                                "ref_audio": str(ref_wav),
                            }
                        )
                    )
                    self.assertEqual(moss_encode_calls, 1)

                    # Re-load clone -> restores _qwen_icl_cache onto freshly loaded clone model!
                    _ = b"".join(
                        rt.synthesize_stream(
                            {
                                "text": "再次克隆。",
                                "mode": "clone",
                                "ref_audio": str(ref_wav),
                                "ref_text": "参考文本",
                            }
                        )
                    )
                    self.assertIn(("参考文本", "fp"), rt._models["clone"]._icl_cache)

                    # Explicit unload clears all models & prompt caches
                    rt.unload()
                    self.assertEqual(rt.status()["loaded_modes"], [])
                    self.assertEqual(len(rt._moss_ref_cache), 0)
                    self.assertEqual(len(rt._qwen_icl_cache), 0)
                finally:
                    rt.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
