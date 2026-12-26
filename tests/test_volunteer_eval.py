import base64
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_volunteer_eval import build_kit, score_volunteer_responses


def test_blind_sessions_follow_the_key_and_omit_source_metadata(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    pairs = []
    for i in range(24):
        pid = f"private_pair_{i}"
        pairs.append(dict(pair_id=pid, corpus="ami" if i < 12 else "sbc", speaker=f"speaker_{i}", split="test"))
        for side in "AB":
            (clips / f"{pid}_{side}.wav").write_bytes(f"{pid}_{side}".encode())
    (tmp_path / "master_manifest.json").write_text(json.dumps({"pairs": pairs}))
    kit = tmp_path / "kit"
    manifest = build_kit(tmp_path, kit)
    assert len(manifest["tasks"]) == 4
    for name, task in manifest["tasks"].items():
        html = (kit / f"{name}.html").read_text()
        assert "private_pair_" not in html and "speaker_" not in html
        data, _ = json.JSONDecoder().raw_decode(html.split("const study=", 1)[1])
        assert data["sessions"] == list(manifest["tasks"])
        assert (data["task"], data["axis"], data["key"]) == (name, task["axis"], manifest["key"])
        for encoded, (idx, flip) in zip(data["clips"], task["rows"], strict=True):
            pid = manifest["pairs"][idx]["pair_id"]
            assert [base64.b64decode(x).decode() for x in encoded] == [f"{pid}_{side}" for side in ("BA" if flip else "AB")]


@pytest.mark.parametrize("votes", [["A", "skip"], "AB", ["tie"]])
def test_scorer_rejects_invalid_exports_before_scoring(tmp_path, votes):
    responses = tmp_path / "responses"
    responses.mkdir()
    key = dict(key="blind", tasks=dict(deck=dict(axis="urgency", rows=[[0, 0], [0, 1]])))
    (tmp_path / "key.json").write_text(json.dumps(key))
    (responses / "votes.json").write_text(json.dumps(dict(key="blind", task="deck", axis="urgency", answers=votes)))
    with pytest.raises(ValueError):
        score_volunteer_responses(tmp_path, responses, tmp_path, tmp_path, tmp_path, None)


def test_pilot_scores_absence_separately_and_never_rates_models(tmp_path):
    responses = tmp_path / "responses"
    responses.mkdir()
    rows = [[i, i % 2] for i in range(5)]
    key = {
        "key": "pilot",
        "study": "audibility_pilot",
        "tasks": {"deck": {"axis": "hesitation", "rows": rows}},
        "pairs": [{"pair_id": str(i)} for i in range(5)],
    }
    (tmp_path / "key.json").write_text(json.dumps(key))
    votes = dict(key="pilot", task="deck", axis="hesitation", answers=["tie", "tie", "unclear", "A", "B"], neither=[0])
    path = responses / "votes.json"
    path.write_text(json.dumps(votes))
    result = score_volunteer_responses(tmp_path, responses, tmp_path, tmp_path, tmp_path, None)
    assert result["audibility"]["hesitation"] == {
        "clear_preference": 2, "neither": 1, "both_similar": 1, "unclear": 1,
    }
    assert result["eval"] == {}
    for invalid in [[-1], [5], [4], [True]]:
        path.write_text(json.dumps({**votes, "neither": invalid}))
        with pytest.raises(ValueError):
            score_volunteer_responses(tmp_path, responses, tmp_path, tmp_path, tmp_path, None)


def test_rank_exports_match_blind_ids_and_reference_margins(tmp_path):
    import hashlib

    import numpy as np
    from build_volunteer_eval import score_rank_export

    base = tmp_path / "v5.pt"
    base.write_bytes(b"reference")
    header = {"phase": "test", "v5": hashlib.sha256(base.read_bytes()).hexdigest(),
              "models": {"chosen": "checkpoint"}, "hesitation": {"models": {"chosen": {}, "chosen_mixed": {}}}}
    (tmp_path / "test.json").write_text(json.dumps(header))
    arrays = {"ids": ["q", "r", "p"], "hesitation_chosen": [0.2, 2.0, -0.1],
              "hesitation_chosen_mixed": [-0.2, 0.2, 0], "hesitation_v5": [1.0, 2.0, -0.3]}
    args = tmp_path, base, "hesitation", {"p": ("B", -0.3), "q": ("B", 1.0)}
    np.savez(tmp_path / "test.npz", **arrays)
    result = score_rank_export(*args)
    assert result == {"chosen": 0.5, "chosen_mixed": 0.75}
    for broken in [{"ids": ["p", "r", "q"]}, {"ids": ["p", "p", "q"]},
                   {"ids": ["q", "r", "s"]}, {"hesitation_chosen": [0.2, 2.0, np.nan]}]:
        np.savez(tmp_path / "test.npz", **(arrays | broken))
        with pytest.raises(ValueError):
            score_rank_export(*args)
