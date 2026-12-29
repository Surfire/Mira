#!/usr/bin/env python3
"""Unit tests for VoxCPM2 integration in workers/tts_worker.py.

Covers:
1. All 3 VoxCPM2 modes (Voice Design, Controllable Cloning, Continuation/Ultimate Cloning)
   on both the fallback `model.generate(...)` path and the cancellable MLX internals path.
2. `compile_model()` invocation and safe exception handling on model load.
3. Bit-exact causal chunked AudioVAE streaming vs non-streaming full decode (zero seam artifacts).
4. LRU `ref_feat` caching keyed by `(model_dir, path, mtime_ns, size, padding_mode)` and unload cleanup.
5. Per-patch `cancel_event` mid-loop abort for low-latency barge-in.
6. 48 kHz vs 24 kHz streaming WAV header & PCM sample counts, plus parameter validation.
7. Text-proportional `max_tokens` ceiling preventing runaway EOS misses.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

import numpy as np

try:
    import mlx.core as mx
    from mlx_audio.tts.models.voxcpm2.audio_vae import AudioVAE
    from mlx_audio.tts.models.voxcpm2.config import AudioVAEConfig
except ImportError:  # pragma: no cover
    mx = None
    AudioVAE = None
    AudioVAEConfig = None


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = REPO_ROOT / "workers" / "tts_worker.py"

_spec = importlib.util.spec_from_file_location("mira_tts_worker", WORKER_PATH)
assert _spec is not None and _spec.loader is not None
tts_worker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tts_worker)


def _write_dummy_wav(path: Path, sample_rate: int = 24000, frames: int = 2400) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wf.writeframes(b"\x00\x00" * frames)


def _parse_wav_header(raw: bytes) -> dict[str, int | bytes]:
    assert len(raw) >= 44, f"WAV header too short: {len(raw)}"
    (
        riff,
        riff_size,
        wave_tag,
        fmt_tag,
        fmt_size,
        audio_fmt,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        data_tag,
        data_size,
    ) = struct.unpack("<4sI4s4sIHHIIHH4sI", raw[:44])
    return {
        "riff": riff,
        "riff_size": riff_size,
        "wave": wave_tag,
        "fmt": fmt_tag,
        "fmt_size": fmt_size,
        "audio_fmt": audio_fmt,
        "channels": channels,
        "sample_rate": sample_rate,
        "byte_rate": byte_rate,
        "block_align": block_align,
        "bits_per_sample": bits_per_sample,
        "data": data_tag,
        "data_size": data_size,
    }


class _FallbackMockVoxCpm2:
    """Minimal mock without VoxCPM2 internals; exercises the `model.generate(...)` fallback path."""

    sample_rate = 48000

    def __init__(self, *, fail_compile: bool = False) -> None:
        self.fail_compile = fail_compile
        self.compile_calls = 0
        self.generate_calls: list[dict] = []

    def compile_model(self) -> None:
        self.compile_calls += 1
        if self.fail_compile:
            raise RuntimeError("simulated compile failure")

    def generate(
        self,
        text: str,
        max_tokens: int = 500,
        ref_audio=None,
        prompt_audio=None,
        prompt_text=None,
        ddpm_steps=None,
        instruct=None,
    ):
        self.generate_calls.append(
            {
                "text": text,
                "max_tokens": max_tokens,
                "ref_audio": ref_audio,
                "prompt_audio": prompt_audio,
                "prompt_text": prompt_text,
                "ddpm_steps": ddpm_steps,
                "instruct": instruct,
            }
        )
        t = np.linspace(0.0, 0.2, 9600, endpoint=False, dtype=np.float32)
        wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        yield SimpleNamespace(audio=wav, sample_rate=self.sample_rate)


class _TinyCausalVoxCpm2:
    """Deterministic VoxCPM2 test harness backed by real MLX + real causal AudioVAE."""

    def __init__(
        self,
        *,
        stop_after_patches: int = 18,
        on_step=None,
        use_real_vae: bool = True,
    ) -> None:
        assert mx is not None
        self.patch_size = 4
        self.feat_dim = 8 if not use_real_vae else 64
        self.audio_start_token = 101
        self.audio_end_token = 102
        self.ref_audio_start_token = 103
        self.ref_audio_end_token = 104
        self.tokenizer = object()
        self.args = SimpleNamespace(
            lm_config=SimpleNamespace(scale_emb=1.0, use_mup=False)
        )
        self.sample_rate = 48000
        self.compile_calls = 0
        self.tokenized_texts: list[str] = []
        self.encode_calls: list[tuple[str, str]] = []
        self.step_count = 0
        self.last_ddpm_steps: int | None = None
        self._stop_after_patches = stop_after_patches
        self._on_step = on_step
        self._hidden_dim = 16

        if use_real_vae:
            assert AudioVAE is not None and AudioVAEConfig is not None
            mx.random.seed(123)
            vae_cfg = AudioVAEConfig(
                encoder_dim=16,
                decoder_dim=64,
                latent_dim=64,
                use_noise_block=False,
            )
            self.audio_vae = AudioVAE(vae_cfg)
        else:
            self.audio_vae = SimpleNamespace(
                latent_dim=self.feat_dim,
                decode_chunk_size=1920,
                out_sample_rate=48000,
                decode=lambda z: mx.ones((z.shape[0], z.shape[1] * 1920)) * 0.2,
            )

        hidden_dim = self._hidden_dim
        feat_dim = self.feat_dim

        class _Embed:
            def __call__(self, tokens):
                b, t = tokens.shape
                return mx.ones((b, t, hidden_dim), dtype=mx.float32) * 0.1

        class _BaseLM:
            embed_tokens = _Embed()

            def __call__(self, inputs_embeds, cache=None):
                step = 0 if cache is None else cache + 1
                out = mx.ones_like(inputs_embeds) * (0.05 * (step + 1))
                return out, step

        class _ResLM:
            def __call__(self, inputs_embeds, cache=None):
                step = 0 if cache is None else cache + 1
                out = mx.ones_like(inputs_embeds) * 0.05
                return out, step

        self.base_lm = _BaseLM()
        self.residual_lm = _ResLM()
        self.feat_encoder = lambda x: mx.zeros(
            (x.shape[0], x.shape[1], hidden_dim), dtype=mx.float32
        )
        self.enc_to_lm_proj = lambda x: x
        self.fsq_layer = lambda x: x
        self.fusion_concat_proj = lambda x: x[:, :, :hidden_dim]
        self.lm_to_dit_proj = lambda x: x
        self.res_to_dit_proj = lambda x: x
        self.stop_proj = lambda x: x

        outer = self

        class _StopHead:
            def __call__(self, x):
                # step_count is incremented inside feat_decoder.sample before stop_head runs
                stop_now = outer.step_count >= outer._stop_after_patches
                logits = mx.array([[0.0, 5.0] if stop_now else [5.0, 0.0]])
                return logits

        class _FeatDecoder:
            def sample(self, mu, n_timesteps, patch_size, cond, cfg_value):
                outer.last_ddpm_steps = int(n_timesteps)
                idx = outer.step_count
                outer.step_count += 1
                if outer._on_step is not None:
                    outer._on_step(outer.step_count)
                # Deterministic per-patch latent pattern so causal decode output is non-trivial
                t = mx.arange(patch_size, dtype=mx.float32)[None, None, :] + (idx * 0.37)
                c = mx.arange(feat_dim, dtype=mx.float32)[None, :, None] * 0.13
                return mx.sin(t + c) * 0.5  # (B=1, D, P)

        self.stop_head = _StopHead()
        self.feat_decoder = _FeatDecoder()

    def compile_model(self) -> None:
        self.compile_calls += 1

    def _tokenize(self, text: str) -> list[int]:
        self.tokenized_texts.append(text)
        return [10 + (i % 50) for i in range(max(1, len(text)))]

    def _encode_wav(self, audio_input: str, padding_mode: str = "right"):
        self.encode_calls.append((audio_input, padding_mode))
        num_patches = 4
        t = mx.arange(num_patches * self.patch_size, dtype=mx.float32).reshape(
            num_patches, self.patch_size, 1
        )
        c = mx.arange(self.feat_dim, dtype=mx.float32).reshape(1, 1, self.feat_dim)
        val = mx.cos((t + c) * 0.1) * (0.3 if padding_mode == "right" else 0.4)
        return val

    def _make_ref_prefix(self, ref_feat):
        ref_len = ref_feat.shape[0]
        z1 = mx.zeros((1, self.patch_size, self.feat_dim), dtype=mx.float32)
        tokens = mx.concatenate(
            [
                mx.array([self.ref_audio_start_token], dtype=mx.int32),
                mx.zeros(ref_len, dtype=mx.int32),
                mx.array([self.ref_audio_end_token], dtype=mx.int32),
            ]
        )
        feats = mx.concatenate([z1, ref_feat, z1], axis=0)
        t_mask = mx.concatenate(
            [
                mx.array([1.0], dtype=mx.float32),
                mx.zeros(ref_len, dtype=mx.float32),
                mx.array([1.0], dtype=mx.float32),
            ]
        )
        a_mask = mx.concatenate(
            [
                mx.array([0.0], dtype=mx.float32),
                mx.ones(ref_len, dtype=mx.float32),
                mx.array([0.0], dtype=mx.float32),
            ]
        )
        return tokens, feats, t_mask, a_mask


class VoxCpm2WorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model_dir = self.root / "voxcpm2-model"
        self.model_dir.mkdir()
        self.ref_wav = self.root / "ref.wav"
        _write_dummy_wav(self.ref_wav)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_runtime(self) -> tts_worker.TtsRuntime:
        rt = tts_worker.TtsRuntime(
            clone_model_dir="",
            custom_voice_model_dir="",
            moss_model_dir="",
            voxcpm2_model_dir=str(self.model_dir),
            idle_unload_secs=0,
        )
        self.addCleanup(rt.shutdown)
        return rt

    def test_request_parsing_and_max_patch_ceiling(self) -> None:
        rt = self._make_runtime()

        # Valid Voice Design request
        parsed = rt._parse_tts_request(
            {
                "text": "你好世界",
                "mode": "voxcpm2",
                "instruct": "温柔年轻女声",
                "sample_rate": 48000,
                "ddpm_steps": 8,
            },
            require_output_path=False,
        )
        self.assertEqual(parsed["mode"], "voxcpm2")
        self.assertEqual(parsed["sample_rate"], 48000)
        self.assertEqual(parsed["ddpm_steps"], 8)
        self.assertEqual(parsed["instruct"], "温柔年轻女声")
        self.assertEqual(parsed["max_tokens"], 500)

        # Invalid sample_rate & ddpm_steps rejected cleanly
        with self.assertRaisesRegex(ValueError, "sample_rate"):
            rt._parse_tts_request(
                {"text": "hi", "mode": "voxcpm2", "sample_rate": 16000},
                require_output_path=False,
            )
        with self.assertRaisesRegex(ValueError, "ddpm_steps"):
            rt._parse_tts_request(
                {"text": "hi", "mode": "voxcpm2", "ddpm_steps": 1},
                require_output_path=False,
            )
        with self.assertRaisesRegex(ValueError, "ddpm_steps"):
            rt._parse_tts_request(
                {"text": "hi", "mode": "voxcpm2", "ddpm_steps": 31},
                require_output_path=False,
            )

        # Text-proportional max patches ceiling catches EOS misses without clipping long text
        short_cap = rt._estimate_voxcpm2_max_patches("你好", 500)
        long_cap = rt._estimate_voxcpm2_max_patches("今天天气真不错，适合出门散步喝杯咖啡。" * 4, 500)
        self.assertLess(short_cap, 40)
        self.assertGreater(long_cap, short_cap * 3)
        self.assertLessEqual(long_cap, 500)

    def test_fallback_three_modes_and_compile_model_resilience(self) -> None:
        rt = self._make_runtime()
        fake = _FallbackMockVoxCpm2(fail_compile=True)

        with mock.patch.object(tts_worker, "load_model", return_value=fake):
            # 1. Voice Design: instruct only, no ref_audio
            out1 = self.root / "design.wav"
            res1 = rt.synthesize(
                {
                    "text": "你好，这是音色设计。",
                    "mode": "voxcpm2",
                    "instruct": "清亮温柔的青年女声",
                    "ddpm_steps": 6,
                    "loudnorm": False,
                    "output_path": str(out1),
                }
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["sample_rate"], 48000)
            self.assertEqual(fake.compile_calls, 1)

            # 2. Controllable Cloning: ref_audio + instruct (+ ref_text present!) -> MUST NOT pass prompt_audio/prompt_text
            out2 = self.root / "controllable.wav"
            res2 = rt.synthesize(
                {
                    "text": "用轻快的语气说这句话。",
                    "mode": "voxcpm2",
                    "ref_audio": str(self.ref_wav),
                    "ref_text": "这是参考音频的原文",
                    "instruct": "开心活泼，语速稍快",
                    "ddpm_steps": 8,
                    "loudnorm": False,
                    "output_path": str(out2),
                }
            )
            self.assertTrue(res2["ok"])

            # 3. Continuation / Ultimate Cloning: ref_audio + ref_text, NO instruct -> passes prompt_audio & prompt_text
            out3 = self.root / "continuation.wav"
            res3 = rt.synthesize(
                {
                    "text": "保持自然连贯的声线。",
                    "mode": "voxcpm2",
                    "ref_audio": str(self.ref_wav),
                    "ref_text": "这是参考音频的原文",
                    "loudnorm": False,
                    "output_path": str(out3),
                }
            )
            self.assertTrue(res3["ok"])

        self.assertEqual(len(fake.generate_calls), 3)
        c_design, c_ctrl, c_cont = fake.generate_calls

        self.assertEqual(c_design["instruct"], "清亮温柔的青年女声")
        self.assertIsNone(c_design["ref_audio"])
        self.assertIsNone(c_design["prompt_audio"])
        self.assertIsNone(c_design["prompt_text"])
        self.assertEqual(c_design["ddpm_steps"], 6)

        self.assertEqual(c_ctrl["ref_audio"], str(self.ref_wav))
        self.assertEqual(c_ctrl["instruct"], "开心活泼，语速稍快")
        self.assertIsNone(c_ctrl["prompt_audio"])
        self.assertIsNone(c_ctrl["prompt_text"])
        self.assertEqual(c_ctrl["ddpm_steps"], 8)

        self.assertEqual(c_cont["ref_audio"], str(self.ref_wav))
        self.assertEqual(c_cont["prompt_audio"], str(self.ref_wav))
        self.assertEqual(c_cont["prompt_text"], "这是参考音频的原文")
        self.assertIsNone(c_cont["instruct"])
        self.assertEqual(c_cont["ddpm_steps"], 10)

    def test_streaming_wav_header_48khz_vs_24khz(self) -> None:
        rt = self._make_runtime()
        fake = _FallbackMockVoxCpm2()

        with mock.patch.object(tts_worker, "load_model", return_value=fake):
            # 1. Explicit 48 kHz streaming
            raw_48k = b"".join(
                rt.synthesize_stream(
                    {
                        "text": "高采样率输出测试",
                        "mode": "voxcpm2",
                        "instruct": "清晰男声",
                        "sample_rate": 48000,
                        "loudnorm": False,
                    }
                )
            )
            hdr_48k = _parse_wav_header(raw_48k)
            self.assertEqual(hdr_48k["riff"], b"RIFF")
            self.assertEqual(hdr_48k["riff_size"], 0xFFFFFFFF)
            self.assertEqual(hdr_48k["sample_rate"], 48000)
            self.assertEqual(hdr_48k["byte_rate"], 96000)
            self.assertEqual(hdr_48k["data_size"], 0xFFFFFFFF)
            pcm_48k_samples = (len(raw_48k) - 44) // 2
            self.assertEqual(pcm_48k_samples, 9600)

            # 2. Default (omitted sample_rate) -> backward-compatible 24 kHz streaming
            raw_24k = b"".join(
                rt.synthesize_stream(
                    {
                        "text": "默认采样率输出测试",
                        "mode": "voxcpm2",
                        "instruct": "清晰男声",
                        "loudnorm": False,
                    }
                )
            )
            hdr_24k = _parse_wav_header(raw_24k)
            self.assertEqual(hdr_24k["sample_rate"], 24000)
            self.assertEqual(hdr_24k["byte_rate"], 48000)
            pcm_24k_samples = (len(raw_24k) - 44) // 2
            self.assertEqual(pcm_24k_samples, 4800)

    @unittest.skipIf(mx is None or AudioVAE is None, "mlx_audio VoxCPM2 not installed")
    def test_internals_three_modes_ref_cache_and_bit_exact_causal_streaming(self) -> None:
        rt = self._make_runtime()
        model = _TinyCausalVoxCpm2(stop_after_patches=18, use_real_vae=True)

        # 1. Bit-exact causal chunked streaming vs full non-streaming decode (Continuation mode)
        model.step_count = 0
        stream_chunks = list(
            rt._generate_voxcpm2_streaming(
                model,
                text="第一句流式平滑测试，验证因果解码无爆音。",
                max_tokens=100,
                ref_audio=str(self.ref_wav),
                ref_text="这是参考文本",
                instruct=None,
                ddpm_steps=7,
                stream=True,
            )
        )
        # 18 patches with first_chunk=6, chunk=10 -> chunks of 6, 10, 2 patches => 3 incremental chunks!
        self.assertEqual(len(stream_chunks), 3)
        self.assertEqual(model.last_ddpm_steps, 7)
        self.assertEqual(
            model.tokenized_texts[-1],
            "这是参考文本第一句流式平滑测试，验证因果解码无爆音。",
        )
        self.assertEqual(
            model.encode_calls,
            [(str(self.ref_wav), "right"), (str(self.ref_wav), "left")],
        )

        # Second call with same ref_audio MUST hit _voxcpm2_ref_cache (zero new _encode_wav calls!)
        model.step_count = 0
        full_chunks = list(
            rt._generate_voxcpm2_streaming(
                model,
                text="第一句流式平滑测试，验证因果解码无爆音。",
                max_tokens=100,
                ref_audio=str(self.ref_wav),
                ref_text="这是参考文本",
                instruct=None,
                ddpm_steps=7,
                stream=False,
            )
        )
        self.assertEqual(len(full_chunks), 1)
        self.assertEqual(
            len(model.encode_calls),
            2,
            "expected _voxcpm2_ref_cache hit on repeated ref_audio",
        )

        streamed_audio = np.concatenate(
            [np.array(c.audio, dtype=np.float32) for c in stream_chunks]
        )
        full_audio = np.array(full_chunks[0].audio, dtype=np.float32)
        self.assertEqual(streamed_audio.shape, full_audio.shape)
        max_diff = float(np.max(np.abs(streamed_audio - full_audio)))
        self.assertLess(
            max_diff,
            1e-5,
            f"causal chunked streaming diverged from full decode: max_diff={max_diff}",
        )

        # 2. Controllable Cloning (ref_audio + instruct + ref_text): uses (instruct)text & only right-padded ref_feat
        model.step_count = 0
        model.encode_calls.clear()
        _write_dummy_wav(self.ref_wav, frames=3600)  # mutate size/mtime -> invalidates cache
        ctrl_chunks = list(
            rt._generate_voxcpm2_streaming(
                model,
                text="开心一点说话",
                max_tokens=50,
                ref_audio=str(self.ref_wav),
                ref_text="应被忽略的续写文本",
                instruct="开心轻快",
                ddpm_steps=5,
                stream=True,
            )
        )
        self.assertGreaterEqual(len(ctrl_chunks), 1)
        self.assertEqual(model.tokenized_texts[-1], "(开心轻快)开心一点说话")
        self.assertEqual(model.encode_calls, [(str(self.ref_wav), "right")])

        # 3. Voice Design (no ref_audio + instruct): no _encode_wav call at all
        model.step_count = 0
        model.encode_calls.clear()
        design_chunks = list(
            rt._generate_voxcpm2_streaming(
                model,
                text="欢迎收听晚间播客",
                max_tokens=50,
                ref_audio="",
                ref_text="",
                instruct="低沉磁性的播音男声",
                ddpm_steps=5,
                stream=True,
            )
        )
        self.assertGreaterEqual(len(design_chunks), 1)
        self.assertEqual(model.tokenized_texts[-1], "(低沉磁性的播音男声)欢迎收听晚间播客")
        self.assertEqual(model.encode_calls, [])

        # Unload clears _voxcpm2_ref_cache
        self.assertGreater(len(rt._voxcpm2_ref_cache), 0)
        rt.unload()
        self.assertEqual(len(rt._voxcpm2_ref_cache), 0)

    @unittest.skipIf(mx is None, "mlx not installed")
    def test_cancel_event_aborts_mid_loop_immediately(self) -> None:
        rt = self._make_runtime()
        cancel_ev = threading.Event()

        def _trigger_cancel(step: int) -> None:
            if step >= 3:
                cancel_ev.set()

        model = _TinyCausalVoxCpm2(
            stop_after_patches=40,
            on_step=_trigger_cancel,
            use_real_vae=False,
        )
        chunks = list(
            rt._generate_voxcpm2_streaming(
                model,
                text="这是一段很长的文本，用于在生成中途测试立刻打断取消机制，确保不会继续占用 GPU 资源。",
                max_tokens=60,
                ref_audio="",
                ref_text="",
                instruct="自然女声",
                ddpm_steps=4,
                stream=True,
                cancel_event=cancel_ev,
            )
        )
        self.assertEqual(
            model.step_count,
            3,
            f"expected immediate mid-loop abort at patch 3, ran {model.step_count} steps",
        )
        self.assertEqual(chunks, [])

    def test_voxcpm2_voice_design_keeps_multi_sentence_single_pass(self) -> None:
        rt = self._make_runtime()
        fake = _FallbackMockVoxCpm2()
        multi_sentence = "陈总，你忙完啦？快过来歇会儿！别总盯着屏幕嘛。"
        with mock.patch.object(tts_worker, "load_model", return_value=fake):
            raw = b"".join(
                rt.synthesize_stream(
                    {
                        "text": multi_sentence,
                        "mode": "voxcpm2",
                        "instruct": "清亮温柔青年女声",
                        "sample_rate": 48000,
                        "loudnorm": False,
                    }
                )
            )
            self.assertGreater(len(raw), 44)
            self.assertEqual(
                len(fake.generate_calls),
                1,
                "Voice Design multi-sentence utterance must stay single-pass to avoid mid-clip speaker drift",
            )
            self.assertEqual(fake.generate_calls[0]["text"], multi_sentence)


if __name__ == "__main__":
    unittest.main()
