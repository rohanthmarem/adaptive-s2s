import copy
import json

import pytest

from scripts import v6_reply_corpus as corpus


def example():
    line = {
        "speaker": "cremad_1001",
        "script_id": "cremad_IEO",
        "script_text": "I stand here.",
        "delivery": "neutral",
        "target_reply": "DO_NOT_EXPOSE",
        "audio_path": "data/delivery/audio/1001_IEO_NEU_XX.wav",
        "system_prompt": "Do not export this.",
        "history": [{"role": "assistant", "text": "Ready yet?"}],
        "split": "test",
        "recording_setup": "cremad_studio",
        "needs_audio": True,
        "evidence": "good",
    }
    second = line | {"delivery": "happy", "audio_path": "data/delivery/audio/1001_IEO_HAP_XX.wav"}
    return {
        "clips": [line, second],
        "pairs": [(0, 1)],
        "expressive_pairs": [],
        "choices": {"cremad_IEO": ["DO_NOT_EXPOSE"]},
    }


def test_projection_excludes_paths_answers_and_nonpublic_rows():
    from scripts.v6_reply_semantic import public_context

    raw = example()
    before = copy.deepcopy(raw)
    safe = public_context(raw)
    assert before == raw
    assert set(safe) == {"clips", "pairs", "expressive_pairs"}
    assert safe["pairs"] == [(0, 1)]
    assert safe["clips"][1]["delivery"] == "happy"
    assert set(safe["clips"][0]) == {"speaker", "script_id", "script_text", "delivery", "history"}
    assert "DO_NOT_EXPOSE" not in json.dumps(safe)
    for key, value in [
        ("audio_path", "not_public"),
        ("speaker", "someone"),
        ("split", "train"),
        ("evidence", "other"),
    ]:
        bad = example()
        bad["clips"][0][key] = value
        with pytest.raises(ValueError):
            public_context(bad)


def test_held_replies_require_complete_arm_and_generation_counts():
    from scripts.v6_reply_semantic import verify

    plan = corpus.PLAN
    k = plan["cohort"]["test"]["clips"]
    replies = {
        arm: {"texts": ["a"] * k, "limited": [False] * (k - 1) + [True]}
        for study, arms in plan["studies"].items()
        for arm in arms + plan["controls"][study]
    }
    score = {"arms": {arm: {"unique": {"at_limit": 1}} for arm in replies}}
    verify(replies, score)
    for key, value in [
        ("texts", ["z"] * (k - 1)),
        ("limited", [False] * k),
        ("limited", [0] * (k - 1) + [1]),
    ]:
        bad = copy.deepcopy(replies)
        bad["text"][key] = value
        with pytest.raises(ValueError):
            verify(bad, score)
    del replies["wide"]
    with pytest.raises(ValueError):
        verify(replies, score)


def test_main_requires_the_test_lock_before_loading_any_text(monkeypatch):
    from scripts import v6_reply_semantic as export

    visits = []

    def fake_read(name):
        visits.append(name)
        raise FileNotFoundError(name)

    monkeypatch.setattr(corpus, "read", fake_read)
    with pytest.raises(FileNotFoundError, match="^test$"):
        export.main()
    assert visits == ["test"]
