import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_decode_live import PRESETS, URL, recipe, verify_server
from inkling_decode import ADAPTER
from probe_decode_slots import compare, slot_plans


def test_live_recipes_identify_the_actual_model_and_both_sides_of_prefill():
    names = set()
    for name in PRESETS:
        result = recipe(name)
        launch = shlex.split(result["launch"])
        replay = shlex.split(result["replay_flags"])
        assert launch[launch.index("--name") + 1] == shlex.split(result["stop"])[-1]
        assert launch.count("8091") == 2 and replay[replay.index("--url") + 1] == URL
        assert ("--append-prefill" in launch) == ("--append-prefill" in replay) == (name != "q4")
        assert launch[launch.index("--ctx") + 1] == "1024"
        names.add(replay[replay.index("--model-id") + 1])
    assert len(names) == len(PRESETS)


def test_reject_a_served_model_with_an_inactive_adapter():
    settings = recipe("q2-streamed")
    responses = {
        "/props": {
            "build_info": "b13718",
            "total_slots": 1,
            "default_generation_settings": {"n_ctx": 1024},
            "model_path": settings["model"],
        },
        "/lora-adapters": [{"id": 0, "scale": 1, "path": str(ADAPTER)}],
        "/health": {"status": "ok"},
        "/v1/models": {"data": [{"id": settings["model"]}]},
    }

    def get(url, timeout):
        response = responses[url.removeprefix(URL)]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: response)

    client = SimpleNamespace(client=SimpleNamespace(get=get))
    assert verify_server(client, settings)["scale"] == 1
    responses["/lora-adapters"][0]["scale"] = 0
    with pytest.raises(ValueError):
        verify_server(client, settings)


def test_single_mib_treatment_crosses_only_one_complete_expert_layout():
    plans = slot_plans()
    below, at = plans["below"], plans["at"]
    assert below["host_expert_layers"] == at["host_expert_layers"]
    assert (below["cache_mib"], at["cache_mib"]) == (666, 667)
    assert below["cache_slots"] == [213, 127]
    assert at["cache_slots"] == [214, 128]
    first = slot_plans("first")
    assert first["below"]["cache_mib"] == 400
    assert first["at"]["cache_mib"] == 401
    assert first["below"]["cache_slots"] == [127, 76]
    assert first["at"]["cache_slots"] == [128, 76]


def test_slot_pairs_fail_on_prompt_drift_and_separate_adjacent_suffix_lengths():
    cases = [SimpleNamespace(example_id=i) for i in (15, 16, 32, 33)]
    results = {
        arm: {
            c.example_id: {
                "prompt_sha256": "same",
                "prompt_n": c.example_id,
                "cache_n": 143,
                "reply_sha256": "changed" if c.example_id == 32 and arm == "at" else "same",
            }
            for c in cases
        }
        for arm in ("below", "at")
    }
    _, groups = compare(cases, results)
    assert [g["n"] for g in groups.values()] == [1, 2, 1]
    assert [g["exact"]["below_vs_at"] for g in groups.values()] == [1, 1, 1]
    results["at"][15]["cache_n"] -= 1
    with pytest.raises(ValueError):
        compare(cases, results)
