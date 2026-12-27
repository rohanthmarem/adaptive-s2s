import base64
import io
import json
import shutil
import subprocess
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_listen as study


def examples():
    return [
        {"key": f"{q}/{region}", "ordinal": q * 2 + i, "arm": name}
        for q in range(25)
        for region in study.REGIONS
        for i, name in enumerate(study.ARMS)
    ]


def test_no_selection_by_results_and_no_repeated_questions():
    jobs = examples()
    rows = [study.sample(jobs, i) for i in range(3)]
    assert Counter(j["key"] for j, _ in chain(*rows)) == Counter({j["key"] for j in jobs})
    for seed, pairs in enumerate(rows):
        assert len({j["key"].split("/")[0] for j, _ in pairs}) == 25
        assert pairs == study.sample(list(reversed(jobs)), seed)
        assert max(Counter(a["arm"] for a, _ in pairs).values()) == 13
        assert sorted(Counter(a["key"].split("/")[1] for a, _ in pairs).values()) == [8, 8, 9]
        for a, b in pairs:
            assert a["key"] == b["key"] and a["arm"] != b["arm"]


def test_incomplete_pairs_cannot_be_silently_skipped():
    jobs = examples()
    for bad in (jobs + jobs[:1], jobs[:-1], jobs[6:]):
        with pytest.raises(ValueError):
            study.sample(bad, 2)


def test_retains_original_arrival_and_user_audio():
    question = np.full(16000, 0.25, np.float32)
    reply = np.zeros(24000 * 6, np.float32)
    reply[72000:84000] = 0.5
    result = study.mix(question, reply)
    merged, rate = sf.read(io.BytesIO(base64.b64decode(result)))
    assert rate == 24000
    assert merged.ndim == 1 and len(merged) == 84000 + rate // 4
    assert merged[12000] == pytest.approx(0.25, abs=1 / 32768)
    assert np.flatnonzero(merged > 0.45)[0] == 72000
    assert np.max(np.abs(merged[26000:71999])) == 0


def test_preserves_overlap_and_no_response():
    original = np.full(16000, 0.75, np.float32)
    silent = np.zeros(48000, np.float32)
    pcm = lambda response: sf.read(io.BytesIO(base64.b64decode(study.mix(original, response))))[0]
    assert len(pcm(silent)) == 48000
    voice = silent.copy()
    voice[10000:20000] = 0.75
    output = pcm(voice)
    assert len(output) >= 24000 and 0.98 < output[11000] <= 1
    assert abs(2 * output[3000] - output[16000]) < 0.001


def test_scripts_cannot_break_out_of_data_section():
    content = {"a": "</script><p>\\n&\u2029"}
    payload = study.encode(content)
    assert "<" not in payload
    assert json.loads(payload) == content


def test_ratings_match_shuffled_arm_and_reject_repeats_and_mixed_forms():
    jobs = examples()
    data = {
        "study": study.identity(jobs, 0),
        "seed": 0,
        "ratings": [
            {
                "id": a["key"],
                "value": ("A" if a["arm"] == study.ARMS[0] else "B")
                if i < 10
                else ("tie", "neither", "skip")[i % 3],
            }
            for i, (a, b) in enumerate(study.sample(jobs, 0)[:16])
        ],
    }
    assert study.tally(data, jobs) == {
        study.ARMS[0]: 10,
        study.ARMS[1]: 0,
        "tie": 2,
        "neither": 2,
        "skip": 2,
        "unseen": 9,
    }
    for wrong in (
        {"seed": 1},
        {"seed": False},
        {"study": "other"},
        {"ratings": data["ratings"][:1] * 2},
        {"ratings": [{"id": data["ratings"][0]["id"], "value": "maybe"}]},
        {"ratings": [{"id": "5672345/new", "value": "A"}]},
        {"ratings": None},
    ):
        with pytest.raises(ValueError):
            study.tally(data | wrong, jobs)


@pytest.mark.skipif(not shutil.which("node"), reason="JavaScript runtime unavailable")
def test_ratings_are_immutable_and_export_only_blind_choices():
    subprocess.run(
        ["node", Path(__file__).with_name("v6_listen_ui.mjs"), study.TEMPLATE],
        check=True,
        timeout=12,
    )
