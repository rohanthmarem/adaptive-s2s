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
        data, _ = json.JSONDecoder().raw_decode(html.split("const {key,task,axis,clips,sessions}=", 1)[1])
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
