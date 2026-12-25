from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from adaptive_s2s.causal_prosody import AFFECT_LABELS, CAUSAL_FEATURES
from adaptive_s2s.delivery_model import RATE
from mine_archive_movies import finalize_labeled_reels, segment_speech_turns
from prepare_multiemotion_corpora import canonical_emotion, iemocap_soft_and_va


def test_canonical_emotion_aliases_cover_all_corpora():
    assert canonical_emotion("anger") == "angry"
    assert canonical_emotion("joy") == "happy"
    assert canonical_emotion("excited") == "happy"
    assert canonical_emotion("sadness") == "sad"
    assert canonical_emotion("ps") == "surprised"
    assert canonical_emotion("whisper") == "calm"
    assert canonical_emotion("confused") is None


def test_iemocap_soft_target_and_human_va_scaling():
    row = {
        "frustrated": 0.6,
        "angry": 0.2,
        "sad": 0.1,
        "disgust": 0.0,
        "excited": 0.0,
        "fear": 0.0,
        "neutral": 0.1,
        "surprise": 0.0,
        "happy": 0.0,
        "EmoVal": 1.5,
        "EmoAct": 4.5,
        "major_emotion": "frustrated",
    }
    soft, va, modal, prob = iemocap_soft_and_va(row)
    assert len(soft) == len(AFFECT_LABELS)
    assert abs(sum(soft) - 1.0) < 1e-4
    assert modal == "angry" and prob > 0.5
    assert va[0] == -0.75 and va[1] == 0.75


def test_archive_movie_segmentation_and_label_finalization(tmp_path: Path):
    # Synthetic audio with 2 speech bursts separated by silence
    audio = np.zeros(int(12.0 * RATE), dtype=np.float32)
    t = np.arange(int(2.2 * RATE), dtype=np.float32) / RATE
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    audio[int(1.5 * RATE) : int(3.7 * RATE)] = tone
    audio[int(6.0 * RATE) : int(8.2 * RATE)] = tone
    segs = segment_speech_turns(audio, skip_head_s=0.0, skip_tail_s=0.0)
    assert len(segs) == 2

    work_dir = tmp_path / "work"
    reels_dir = work_dir / "reels"
    labels_dir = work_dir / "labels"
    reels_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    clip_wav = work_dir / "clip_01.wav"
    sf.write(clip_wav, tone, RATE)

    reel_info = {
        "reel_id": "reel_00",
        "wav_path": str(clip_wav),
        "duration_ms": 2200,
        "n_clips": 1,
        "clips": [
            {
                "index": 1,
                "clip_id": "his_girl_friday_001000",
                "film_id": "his_girl_friday",
                "holdout": False,
                "start_ms": 0,
                "end_ms": 2200,
                "dur_s": 2.2,
                "transcript": "Oh sure, that went just wonderfully.",
                "wav_path": str(clip_wav),
            }
        ],
    }
    (reels_dir / "reel_00.json").write_text(json.dumps(reel_info))
    (work_dir / "reels_index.json").write_text(json.dumps({"total_selected": 1, "n_reels": 1, "reels": [reel_info]}))
    (labels_dir / "reel_00.json").write_text(
        json.dumps(
            {
                "labels": [
                    {
                        "clip_id": "his_girl_friday_001000",
                        "heard_emotion": "sarcastic",
                        "secondary_emotion": "angry",
                        "is_sarcastic": True,
                        "is_hesitant": False,
                        "valence": -0.45,
                        "arousal": 0.35,
                        "audio_quality": "clean",
                        "delivery_note": "dry mocking emphasis",
                        "natural_reply": "Sounds like it really fell apart—what happened?",
                    }
                ]
            }
        )
    )
    out_corpus = tmp_path / "archive_corpus"
    summary = finalize_labeled_reels(work_dir, labels_dir, out_corpus)
    assert summary["count"] == 1
    assert summary["sarcastic_count"] == 1
    X = np.load(out_corpus / "x20_f16.npy")
    assert X.shape == (1, 256, CAUSAL_FEATURES)
