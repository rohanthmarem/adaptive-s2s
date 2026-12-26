from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.causal_prosody import (
    RANKING_SUMMARY_DIM,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    CausalProsodyStudent,
    ProsodyQuantiles,
    extract_causal_frames,
    extract_ranking_summary,
    get_speaker_ranking_baseline,
    load_causal_student,
    update_speaker_ranking_baseline,
)
from adaptive_s2s.delivery_model import HOP, RATE, STEPS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from aggregate_astra_rankings import aggregate_shards, unflip


def _tone(duration_s: float, f0_start: float, f0_end: float, amp: float = 0.25) -> np.ndarray:
    n = int(round(duration_s * RATE))
    t = np.arange(n, dtype=np.float32) / RATE
    f_t = f0_start * ((f0_end / f0_start) ** (t / max(duration_s, 1e-4)))
    phase = 2.0 * np.pi * np.cumsum(f_t) / RATE
    return (amp * (0.6 * np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase))).astype(np.float32)


def test_causal_ranking_head_strict_prefix_invariance():
    torch.manual_seed(11)
    model = CausalProsodyStudent(
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
        with_ranking_head=True,
    ).eval()
    q = ProsodyQuantiles()

    prefix = _tone(1.6, 150.0, 210.0)
    future_a = _tone(1.6, 210.0, 110.0, amp=0.45)
    future_b = np.zeros_like(future_a)
    n_prefix_ticks = (len(prefix) // HOP) // STEPS

    fa, axa, _ = extract_causal_frames(np.concatenate([prefix, future_a]))
    fb, axb, _ = extract_causal_frames(np.concatenate([prefix, future_b]))
    pa = model.predict_events(fa)
    pb = model.predict_events(fb)

    sa, mta = extract_ranking_summary(fa, axa, model, pa, q, end_tick=n_prefix_ticks)
    sb, mtb = extract_ranking_summary(fb, axb, model, pb, q, end_tick=n_prefix_ticks)
    assert sa.shape == (RANKING_SUMMARY_DIM,)
    assert np.allclose(sa, sb, atol=1e-5)
    assert np.allclose(mta, mtb, atol=1e-5)

    hb = np.zeros(128, dtype=np.float32)
    ub = np.zeros(RANKING_SUMMARY_DIM, dtype=np.float32)
    ra = model.predict_ranking_turn(pa["hidden"], sa, hb, ub, 0.0, 0, n_prefix_ticks)
    rb = model.predict_ranking_turn(pb["hidden"], sb, hb, ub, 0.0, 0, n_prefix_ticks)
    assert ra is not None and rb is not None
    assert abs(ra["hesitation_logit"] - rb["hesitation_logit"]) < 1e-5
    assert abs(ra["urgency_logit"] - rb["urgency_logit"]) < 1e-5


def test_past_only_speaker_baseline_updates_only_after_scoring():
    torch.manual_seed(19)
    model = CausalProsodyStudent(
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
        with_ranking_head=True,
    ).eval()
    t1 = _tone(1.2, 140.0, 170.0)
    t2 = _tone(1.2, 160.0, 220.0)
    t3_a = _tone(1.2, 120.0, 100.0)
    t3_b = _tone(1.2, 240.0, 300.0)

    an_a = CausalProsodyAnalyzer(student=model, quantiles=ProsodyQuantiles())
    an_b = CausalProsodyAnalyzer(student=model, quantiles=ProsodyQuantiles())

    r1a = an_a.analyze(t1, "first turn here")
    r1b = an_b.analyze(t1, "first turn here")
    assert r1a.ranking_logits == r1b.ranking_logits
    assert an_a.state.speaker_turns_seen == 1

    r2a = an_a.analyze(t2, "second turn here")
    r2b = an_b.analyze(t2, "second turn here")
    assert r2a.ranking_logits == r2b.ranking_logits
    assert an_a.state.speaker_turns_seen == 2

    an_a.analyze(t3_a, "third turn a")
    an_b.analyze(t3_b, "third turn b")
    assert r2a.ranking_logits == r2b.ranking_logits

    silent = np.zeros(int(0.8 * RATE), dtype=np.float32)
    r_sil = an_a.analyze(silent, "quiet")
    assert r_sil.evidence == "missing"
    assert r_sil.urgency_score == 0.0
    assert r_sil.hesitation_score == 0.0


def test_checkpoint_roundtrip_preserves_ranking_head(tmp_path: Path):
    torch.manual_seed(7)
    model = CausalProsodyStudent(
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
        with_ranking_head=True,
    ).eval()
    ckpt = tmp_path / "student.pt"
    torch.save(
        {
            "version": "causal_prosody_v5_rank",
            "with_unit_head": True,
            "with_stance_head": True,
            "with_overlap_head": True,
            "with_affect_head": True,
            "with_ranking_head": True,
            "ranking_summary_dim": RANKING_SUMMARY_DIM,
            "quantiles": {},
            "weights": model.state_dict(),
        },
        ckpt,
    )
    loaded, _, _ = load_causal_student(ckpt)
    assert loaded.ranking_head is not None
    assert loaded.with_ranking_head is True


def test_aggregate_shards_unflips_and_scores_cross_session_qc(tmp_path: Path):
    assert unflip("A", 1) == "B"
    assert unflip("B", 1) == "A"
    assert unflip("tie", 1) == "tie"
    assert unflip("unclear", 1) == "unclear"

    shards = tmp_path / "shards"
    shards.mkdir()
    master = {
        "dataset_key": "abc123",
        "pairs": [
            {"pair_id": "p0000", "corpus": "ami", "split": "train", "meeting": "M1", "speaker": "S1", "timeline_key": "ami:M1:S1", "spans": [[0, 2], [20, 22]]},
            {"pair_id": "p0001", "corpus": "sbc", "split": "test", "meeting": "S1", "speaker": "S2", "timeline_key": "sbc:S1:S2", "spans": [[0, 2], [20, 22]]},
        ],
        "shard_secret": {
            "shard_00": [
                {"blind_id": "s00_000", "pair_id": "p0000", "flip": 0, "is_qc_reverse": False},
                {"blind_id": "s00_001", "pair_id": "p0001", "flip": 1, "is_qc_reverse": False},
            ],
            "shard_01": [
                {"blind_id": "s01_000", "pair_id": "p0000", "flip": 1, "is_qc_reverse": True},
            ],
        },
    }
    (tmp_path / "master_manifest.json").write_text(json.dumps(master))
    (shards / "shard_00_blind.json").write_text(
        json.dumps(
            [
                {"blind_id": "s00_000", "wav_a": "/tmp/p0000_A.wav", "wav_b": "/tmp/p0000_B.wav"},
                {"blind_id": "s00_001", "wav_a": "/tmp/p0001_B.wav", "wav_b": "/tmp/p0001_A.wav"},
            ]
        )
    )
    (shards / "shard_01_blind.json").write_text(
        json.dumps(
            [
                {"blind_id": "s01_000", "wav_a": "/tmp/p0000_B.wav", "wav_b": "/tmp/p0000_A.wav"},
            ]
        )
    )
    (shards / "shard_00_pred.json").write_text(
        json.dumps(
            {
                "shard": "shard_00",
                "model": "gpt-6.3-astra",
                "items": [
                    {"blind_id": "s00_000", "hesitation": "A", "urgency": "tie"},
                    {"blind_id": "s00_001", "hesitation": "A", "urgency": "B"},
                ],
            }
        )
    )
    (shards / "shard_01_pred.json").write_text(
        json.dumps(
            {
                "shard": "shard_01",
                "model": "gpt-6.3-astra",
                "items": [
                    {"blind_id": "s01_000", "hesitation": "B", "urgency": "tie"},
                ],
            }
        )
    )
    out = tmp_path / "agg.json"
    rep = aggregate_shards(tmp_path, None, out)
    by_id = {p["pair_id"]: p for p in rep["pairs"]}
    assert by_id["p0000"]["hesitation"] == "A"
    assert by_id["p0001"]["hesitation"] == "B"
    assert by_id["p0001"]["urgency"] == "A"
    assert rep["cross_session_reverse_qc"]["hesitation"]["exact_match"] == 1
    assert rep["cross_session_reverse_qc"]["urgency"]["exact_match"] == 1
