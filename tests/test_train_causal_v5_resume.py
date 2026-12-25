from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_causal_v5 as v5


def test_atomic_write_text_replaces_without_tmp_leftover(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "out.txt"
    v5._atomic_write_text(target, "first\n")
    assert target.read_text() == "first\n"
    v5._atomic_write_text(target, "second\n")
    assert target.read_text() == "second\n"
    assert [p.name for p in target.parent.iterdir()] == ["out.txt"]


def test_load_jsonl_if_complete_validates_count_and_json(tmp_path: Path) -> None:
    path = tmp_path / "cues.jsonl"
    assert v5._load_jsonl_if_complete(path, 2) is None

    path.write_text(json.dumps({"id": "a"}) + "\n")
    assert v5._load_jsonl_if_complete(path, 2) is None

    path.write_text(json.dumps({"id": "a"}) + "\n{bad\n")
    assert v5._load_jsonl_if_complete(path, 2) is None

    path.write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}) + "\n")
    rows = v5._load_jsonl_if_complete(path, 2)
    assert rows == [{"id": "a"}, {"id": "b"}]


def test_oof_fold_roundtrip_and_rejection(tmp_path: Path) -> None:
    oof_dir = tmp_path / "oof_folds"
    cues = [{"id": "1", "tone": "sad"}, {"id": "2", "tone": "neutral"}]
    summary = {"fold": 2, "n_oof": 2, "temp": 1.1, "top2_margin": 0.06, "val_suite": {"_private": 1, "ok": 2}}

    v5._save_oof_fold(oof_dir, 2, cues, summary)
    loaded = v5._load_oof_fold_if_complete(oof_dir, 2, 2)
    assert loaded is not None
    loaded_cues, loaded_summary = loaded
    assert loaded_cues == cues
    assert loaded_summary["fold"] == 2
    assert loaded_summary["n_oof"] == 2
    assert "_private" not in loaded_summary["val_suite"]

    assert v5._load_oof_fold_if_complete(oof_dir, 2, 3) is None
    assert v5._load_oof_fold_if_complete(oof_dir, 1, 2) is None

    (oof_dir / "fold_2_summary.json").unlink()
    assert v5._load_oof_fold_if_complete(oof_dir, 2, 2) is None


def test_validate_resume_ckpt_dims() -> None:
    v5._validate_resume_ckpt({"frame_dim": 112, "tick_dim": 160}, 112, 160)
    with pytest.raises(ValueError):
        v5._validate_resume_ckpt({"frame_dim": 96, "tick_dim": 160}, 112, 160)
    with pytest.raises(ValueError):
        v5._validate_resume_ckpt({"frame_dim": 112, "tick_dim": 128}, 112, 160)


def test_group_development_speakers_by_majority_with_stable_ties():
    rows = [dict(corpus="extra", speaker="a", fold=f) for f in [3, 2, 1, 2]]
    rows += [dict(corpus="other", speaker="a", fold=f) for f in [4, 3]]
    v5.group_speaker_folds(rows)
    assert [r["fold"] for r in rows] == [2, 2, 2, 2, 3, 3]


@pytest.mark.parametrize("corpus,folds", [("meld", [-1, 0]), ("cremad", [0, 1]), ("ravdess", [3, 4])])
def test_grouping_never_reassigns_protected_speakers(corpus, folds):
    rows = [dict(corpus=corpus, speaker="a", fold=f) for f in folds]
    with pytest.raises(ValueError):
        v5.group_speaker_folds(rows)
