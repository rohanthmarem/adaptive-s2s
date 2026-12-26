import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_synthesis_listen import blind, count_votes, pack, tally, write_page
from synthesis_study import panel_pairs


def test_blinding_balances_position_and_hides_method_and_voice_names(tmp_path):
    pairs = panel_pairs({})
    data = {}
    for i, (key, a, b) in enumerate(pairs):
        for j, arm in enumerate((a, b)):
            samples = np.sin((i + j + 4) * np.arange(24000) * 0.01) * 0.25
            data[key, arm] = samples.astype("float32")
    items, answer_key = blind(pairs, data.__getitem__)
    assert len(items) == len(answer_key) == len({item["id"] for item in items}) == 16
    assert sum(r["candidate"] == "A" for r in answer_key.values()) == 8
    assert [r["id"] for r in items] == [r["id"] for r in blind(pairs, data.__getitem__)[0]]
    page = write_page(tmp_path, items, answer_key)
    html = page.read_text()
    assert "https://" not in html and "http://" not in html
    assert "connect-src 'none'" in html and "localStorage" in html and "download" in html
    for key, a, b in pairs:
        assert key not in html and b not in html
        if "_" in a:
            assert a not in html
    stored = json.loads((tmp_path / "listen-key.json").read_text())
    assert stored["trials"] == answer_key


def test_audio_embedding_is_finite_full_length_and_playable():
    pcm = (0.25 * np.sin(0.12 * np.arange(30000))).astype(np.float32)
    clip = pack(pcm)
    audio, rate = sf.read(io.BytesIO(base64.b64decode(clip["wav"])), dtype="float32")
    assert rate == 24000
    np.testing.assert_allclose(audio, pcm, atol=1 / 32768)
    assert len(clip["bars"]) == 96
    assert max(clip["bars"]) <= 100
    for invalid in (np.array([np.nan] * 500), np.array([]), np.array([1.05] * 500)):
        with pytest.raises(ValueError):
            pack(invalid)


def test_partial_export_keeps_tie_and_unsure_separate_and_rejects_mixed_studies():
    key = dict(study="one", trials={str(i): {"candidate": "A"} for i in range(5)})
    rows = [dict(id=str(i), choice=v, plays={"A": 1, "B": 2}) for i, v in enumerate("ABTU")]
    votes = dict(study="one", responses=rows)
    assert count_votes(key, votes) == dict(candidate=1, control=1, tie=1, unsure=1, remaining=1)
    for i, trial in enumerate(key["trials"].values()):
        trial["coverage"] = "unseen" if i < 3 else "prior_misses"
    assert tally(key, votes) == {
        "unseen": dict(candidate=1, control=1, tie=1, unsure=0, remaining=0),
        "prior_misses": dict(candidate=0, control=0, tie=0, unsure=1, remaining=1),
    }
    for invalid in (votes | {"study": "two"}, votes | {"responses": [*rows, rows[1]]},
                    votes | {"responses": [rows[0] | {"plays": {"A": 0, "B": 1}}]}):
        with pytest.raises(ValueError):
            count_votes(key, invalid)
