from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase5_dataset as p5


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_collect_and_exclude_overlapping_speakers_before_filtering(tmp_path: Path) -> None:
    dev_path = tmp_path / "oof_train_cues.jsonl"
    test_path = tmp_path / "test_cues.jsonl"
    _write_jsonl(
        dev_path,
        [
            {"id": "d1", "corpus": "meld", "speaker": "Ross", "label": "happy", "evidence": "overlap"},
            {"id": "d2", "corpus": "cremad", "speaker": "C01", "label": "sad", "evidence": "good", "modal_human_label": "angry", "human_agree_acted": 0.2},
            {"id": "d3", "corpus": "ravdess", "speaker": "R01", "label": "neutral", "evidence": "good"},
        ],
    )
    _write_jsonl(
        test_path,
        [
            {"id": "t1", "corpus": "meld", "speaker": "Ross", "label": "happy", "evidence": "good"},
            {"id": "t2", "corpus": "meld", "speaker": "Ross", "label": "sad", "evidence": "overlap"},
            {"id": "t3", "corpus": "cremad", "speaker": "C01", "label": "sad", "evidence": "good", "modal_human_label": "sad", "human_agree_acted": 0.9},
            {"id": "t4", "corpus": "meld", "speaker": "Phoebe", "label": "happy", "evidence": "good"},
        ],
    )

    dev_speakers = p5._collect_source_speakers(dev_path)
    assert dev_speakers == {"Ross", "C01", "R01"}

    stats: dict[str, int] = {}
    pools = p5._load_v5_cue_pools(test_path, exclude_speakers=dev_speakers, excluded_stats=stats)
    assert stats == {"excluded_test_rows": 3, "excluded_test_speakers": 2}
    assert [r["speaker"] for r in pools["happy"]] == ["Phoebe"]
    assert "sad" not in pools


def test_build_phase5_datasets_uses_unprefixed_real_ids_and_distinct_fallbacks(tmp_path: Path) -> None:
    emos = ("neutral", "happy", "sad", "angry", "fearful", "calm", "surprised", "disgusted")
    dev_rows = [
        {"id": f"d_{e}", "corpus": "meld", "speaker": f"dev_{e}", "label": e, "evidence": "good", "compact_cue": f"w1 terminal=flat length=usual rate=stable tone={e} evidence=good"}
        for e in emos
    ]
    dev_rows.append({"id": "d_shared", "corpus": "meld", "speaker": "shared_meld_spk", "label": "happy", "evidence": "overlap", "compact_cue": "evidence=overlap"})
    dev_rows.append({"id": "d_nospeaker", "corpus": "expresso", "speaker": "", "label": "hesitant", "is_hesitant": True, "evidence": "good", "compact_cue": "w1 terminal=rise length=long rate=slower evidence=good"})

    test_rows = [
        {"id": f"t_{e}", "corpus": "meld", "speaker": f"test_{e}", "label": e, "evidence": "good", "compact_cue": f"w1 terminal=flat length=usual rate=stable tone={e} evidence=good"}
        for e in emos
    ]
    test_rows.append({"id": "t_shared_1", "corpus": "meld", "speaker": "shared_meld_spk", "label": "happy", "evidence": "good", "compact_cue": "w1 terminal=flat length=usual rate=stable tone=happy evidence=good"})
    test_rows.append({"id": "t_shared_2", "corpus": "meld", "speaker": "shared_meld_spk", "label": "sad", "evidence": "overlap", "compact_cue": "evidence=overlap"})
    test_rows.append({"id": "t_nospeaker", "corpus": "expresso", "speaker": "", "label": "hesitant", "is_hesitant": True, "evidence": "good", "compact_cue": "w1 terminal=rise length=long rate=slower evidence=good"})

    _write_jsonl(tmp_path / "oof_train_cues.jsonl", dev_rows)
    _write_jsonl(tmp_path / "test_cues.jsonl", test_rows)
    (tmp_path / "sbc_ami_pools.json").write_text(
        json.dumps(
            {
                "sbc_tr": ["terminal=rise length=long rate=slower evidence=good"],
                "ov_tr": ["evidence=overlap"],
                "sbc_te": ["terminal=rise length=long rate=slower evidence=good"],
                "ov_te": ["evidence=overlap"],
            }
        )
    )

    tr, ev, meta = p5.build_phase5_datasets(v5_dir=tmp_path, seed=7)
    tr_spks = {r.speaker for r in tr}
    ev_spks = {r.speaker for r in ev}

    assert not (tr_spks & ev_spks)
    assert "dev_happy" in tr_spks
    assert "test_happy" in ev_spks
    assert "tr_dev_happy" not in tr_spks
    assert "ev_test_happy" not in ev_spks
    assert "shared_meld_spk" not in ev_spks
    assert "tr_ami_ov" in tr_spks
    assert "ev_ami_ov" in ev_spks
    assert meta["excluded_overlap_test_rows"] == 2
    assert meta["excluded_overlap_test_speakers"] == 1
