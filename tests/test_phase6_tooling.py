from __future__ import annotations

import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_phase6_real_dataset import (
    build_cremad_contrast_manifest,
    build_ravdess_contrast_manifest,
)
from generate_phase6_synth_tts import build_synth_tts_plan
from phase6_audio_dataset import build_32clip_wiring_template, validate_phase6_manifest
from plot_audio_hnet import save_boundary_comparison_html
from record_phase6_wiring import create_recorder_server
from run_phase6_colab import build_colab_run_command, create_single_payload_tarball
from train_audio_hnet import train_hnet_on_tensors
from train_qwen35_audio import load_preextracted_tick_cache

from inkling_duplex.llm import Turn
from inkling_duplex.qwen_audio_bridge import BridgeConfig, Qwen35AudioBridge
from inkling_duplex.qwen_audio_runtime import EndpointBufferedQwenAudio


def _make_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_recorder_server_upload_validation_and_playback(tmp_path: Path) -> None:
    rows = build_32clip_wiring_template(audio_root=str(tmp_path / "wavs"))
    manifest = tmp_path / "wiring_32.jsonl"
    server = create_recorder_server(rows, manifest, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html_body = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "Phase 6 · 32-Clip Wiring Recorder" in html_body

        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
        assert status["total"] == 32 and status["recorded"] == 0

        eid = rows[0].example_id
        silent_req = urllib.request.Request(
            f"{base}/api/upload?example_id={eid}",
            data=_make_wav_bytes(np.zeros(8000, dtype=np.float32)),
            method="POST",
        )
        try:
            urllib.request.urlopen(silent_req)
            raise AssertionError("Silent audio should be rejected")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        t = np.linspace(0.0, 0.6, 9600, dtype=np.float32)
        tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        good_req = urllib.request.Request(
            f"{base}/api/upload?example_id={eid}",
            data=_make_wav_bytes(tone, 16000),
            method="POST",
        )
        uploaded = json.loads(urllib.request.urlopen(good_req).read().decode("utf-8"))
        assert uploaded["samples"] == 9600
        assert Path(rows[0].audio_path).is_file()

        status_after = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
        assert status_after["recorded"] == 1
        audio_bytes = urllib.request.urlopen(f"{base}/api/audio?example_id={eid}").read()
        assert audio_bytes[:4] == b"RIFF"
    finally:
        server.shutdown()
        server.server_close()


def test_hnet_pretrain_on_piecewise_320d_ticks_and_boundary_plot(tmp_path: Path) -> None:
    torch.manual_seed(31)
    width = 320
    items = []
    for _ in range(8):
        segs = [torch.randn(1, width).repeat(5, 1) + 0.05 * torch.randn(5, width) for _ in range(4)]
        h = torch.cat(segs, dim=0)
        e = torch.rand(h.size(0))
        s = torch.ones(h.size(0))
        items.append((h, e, s))

    hnet, summary = train_hnet_on_tensors(
        items[:6],
        items[6:],
        target_ratio=4.0,
        steps=20,
        batch_size=3,
        lr=3e-3,
        seed=31,
    )
    assert summary["width"] == 320
    assert summary["history"][-1]["total_loss"] < summary["history"][0]["total_loss"]
    assert summary["val_hnet"]["chunks_per_sec"] > 0
    assert summary["val_uniform"]["chunks_per_sec"] > 0

    h, e, s = items[6]
    out, _ = hnet(h.unsqueeze(0), energy=e.unsqueeze(0), snr=s.unsqueeze(0))
    plot_path = save_boundary_comparison_html(
        tmp_path / "boundaries.html",
        title="Test Boundary Plot",
        transcript="I can do the early swim.",
        energy=e.tolist(),
        uniform_spans=[(0, 4), (4, 8), (8, 12), (12, 16), (16, 20)],
        hnet_spans=out.chunk_spans[0],
        hnet_probs=out.boundary_probs[0].tolist(),
    )
    content = plot_path.read_text()
    assert "<svg" in content and "Causal Audio H-Net Dynamic Chunker" in content


def test_colab_run_command_builder() -> None:
    cmd = build_colab_run_command(
        account="vm",
        gpu="L4",
        manifest=Path("out/phase6/wiring_32.jsonl"),
        audio_root=Path("data/phase6_wiring"),
        v6_checkpoint=Path("out/v6/student.pt"),
        local_out=Path("out/phase6/colab"),
        arm="paired",
        chunker="uniform",
        allow_single_split=True,
    )
    assert cmd[:4] == ["colab-pool", "run", "--account", "vm"]
    assert "--gpu" in cmd and "L4" in cmd
    assert "--allow-single-split" in cmd
    assert "scripts/train_qwen35_audio.py" in cmd


class _FakeTokenizer:
    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        assert enable_thinking is False
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        return "".join(parts) + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 80) for c in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "Okay, early swim it is." if token_ids else ""


class _FakeGenerateLM(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.seen_shapes: list[tuple[int, ...]] = []

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def generate(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, max_new_tokens: int, do_sample: bool
    ):
        self.seen_shapes.append(tuple(inputs_embeds.shape))
        return torch.tensor([[50, 51, 52]], dtype=torch.long)


def test_endpoint_buffered_runtime_buffers_cancels_and_injects_audio() -> None:
    lm = _FakeGenerateLM(vocab=128, dim=32)
    bridge = Qwen35AudioBridge(
        BridgeConfig(
            encoder_width=320,
            llm_dim=32,
            projector_hidden=64,
            chunker_kind="uniform",
            uniform_stride=4,
            audio_start_id=120,
            audio_pad_id=121,
            audio_end_id=122,
        )
    )

    def extractor(audio: np.ndarray):
        ticks = max(1, len(audio) // 1280)
        return torch.ones(ticks, 320), torch.full((ticks,), 0.2), torch.ones(ticks)

    runtime = EndpointBufferedQwenAudio(
        lm,
        _FakeTokenizer(),
        bridge,
        extractor,
        system_prompt="Be concise.",
    )
    runtime.push_audio(np.ones(2560, dtype=np.float32))
    runtime.reset_buffer()
    assert lm.seen_shapes == []

    runtime.push_audio(np.ones(5120, dtype=np.float32))
    runtime.push_audio(np.ones(5120, dtype=np.float32))
    res = runtime.finalize_turn(
        [Turn("user", "earlier", cue_suffix="stale_cue"), Turn("assistant", "Want to swim?")],
        "I can do the early swim.",
    )
    assert res.buffered_samples == 10240
    assert res.num_audio_tokens == 2
    assert res.text == "Okay, early swim it is."

    runtime.push_audio(np.ones(10240, dtype=np.float32))
    res_noisy = runtime.finalize_turn([], "I can do the early swim.", noisy=True)
    assert res_noisy.num_audio_tokens == 1


def test_cremad_disjoint_builder_synth_plan_and_tick_cache(tmp_path: Path) -> None:
    meta = []
    specs = [
        (0, "cremad_01", "IEO", "It's eleven o'clock."),
        (4, "cremad_02", "MTI", "Maybe tomorrow it will be cold."),
        (-1, "cremad_03", "TIE", "That is exactly what happened."),
    ]
    for fold, spk, scode, text in specs:
        for emo in ("neutral", "happy", "sad"):
            meta.append(
                {
                    "id": f"{spk}_{scode}_{emo}",
                    "corpus": "cremad",
                    "path": f"data/delivery/audio/{spk}_{scode}_{emo}.wav",
                    "speaker": spk,
                    "fold": fold,
                    "sentence_code": scode,
                    "text": text,
                    "label": emo,
                    "modal_human_label": emo,
                    "human_agree_acted": 0.8,
                }
            )
    meta_path = tmp_path / "affect_meta.json"
    meta.extend(
        [
            {
                "id": "rav_01_kids_neutral",
                "corpus": "ravdess",
                "path": "data/delivery/audio/rav_01_kids_neutral.wav",
                "speaker": "01",
                "fold": 0,
                "text": "Kids are talking by the door.",
                "label": "neutral",
            },
            {
                "id": "rav_01_kids_happy",
                "corpus": "ravdess",
                "path": "data/delivery/audio/rav_01_kids_happy.wav",
                "speaker": "01",
                "fold": 0,
                "text": "Kids are talking by the door.",
                "label": "happy",
            },
            {
                "id": "rav_02_dogs_calm",
                "corpus": "ravdess",
                "path": "data/delivery/audio/rav_02_dogs_calm.wav",
                "speaker": "02",
                "fold": 4,
                "text": "Dogs are sitting by the door.",
                "label": "calm",
            },
            {
                "id": "rav_02_dogs_sad",
                "corpus": "ravdess",
                "path": "data/delivery/audio/rav_02_dogs_sad.wav",
                "speaker": "02",
                "fold": 4,
                "text": "Dogs are sitting by the door.",
                "label": "sad",
            },
        ]
    )
    meta_path.write_text(json.dumps(meta))
    rows = build_cremad_contrast_manifest(meta_path, min_human_agree=0.5)
    summary = validate_phase6_manifest(rows, check_files=False)
    assert summary["by_split"]["train"] > 0
    assert summary["by_split"]["val"] > 0
    assert summary["by_split"]["test"] > 0

    rav_rows = build_ravdess_contrast_manifest(meta_path)
    rav_summary = validate_phase6_manifest(rav_rows, check_files=False)
    assert (
        rav_summary["pairs"] == 2
        and rav_summary["by_split"]["train"] == 3
        and rav_summary["by_split"]["val"] == 2
    )

    synth_rows = build_synth_tts_plan(audio_root=str(tmp_path / "synth"))
    synth_summary = validate_phase6_manifest(synth_rows, check_files=False)
    assert synth_summary["pairs"] == 50
    missing_train = [r for r in rows if r.split == "train" and r.delivery == "missing_fact"]
    missing_test = [r for r in rows if r.split == "test" and r.delivery == "missing_fact"]
    assert len(missing_train) == 52 and len(missing_test) == 2

    cache_path = tmp_path / "tick_cache.pt"
    torch.save(
        {
            "encoder_width": 384,
            "v6_checkpoint": "scale_medium232_29.pt",
            "entries": {
                "a.wav": {
                    "hidden": torch.ones(6, 384, dtype=torch.float16),
                    "energy": torch.ones(6, dtype=torch.float16),
                    "snr": torch.ones(6, dtype=torch.float16),
                }
            },
        },
        cache_path,
    )
    width, entries = load_preextracted_tick_cache(cache_path)
    assert width == 384 and entries["a.wav"].hidden.shape == (6, 384)

    src_dir = tmp_path / "src"
    scripts_dir = tmp_path / "scripts"
    src_dir.mkdir()
    scripts_dir.mkdir()
    (src_dir / "a.py").write_text("x = 1\n")
    (scripts_dir / "b.py").write_text("y = 2\n")
    manifest_p = tmp_path / "m.jsonl"
    manifest_p.write_text("{}\n")
    tar_path = create_single_payload_tarball(
        tmp_path / "payload.tar.gz",
        src_dir=src_dir,
        scripts_dir=scripts_dir,
        manifest=manifest_p,
        tick_cache=cache_path,
    )
    assert tar_path.is_file() and tar_path.stat().st_size > 0
