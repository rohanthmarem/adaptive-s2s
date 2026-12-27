import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import v6_delivery_infer as infer


def prompt(**values):
    n = values["num_audio_tokens"]
    mark = [248070] + [248076] * n + [248071] if n else []
    assert values["user_text"] == "public input"
    return [7] + mark + [6]


def source(a="yellow", b="blue"):
    return [
        {"text": "public input", "teacher_response": x, "split": "test", "utterance_id": "u"}
        for x in (a, b)
    ]


def make():
    return infer.options(source(), prompt, lambda x: [ord(x[0])], [222, 223])


def test_choices_independent_of_answer_order_or_delivery():
    left = make()
    assert left == infer.options(
        source("blue", "yellow"), prompt, lambda x: [ord(x[0])], [222, 223]
    )
    assert left["answers"] == [[98, 222], [121, 222]]
    assert left["audio"].count(248076) == 8 and left["text"] == [7, 6]
    same = infer.options(source("yellow", "yellow"), prompt, lambda x: [1], [222, 223])
    assert same["answers"] == [[1, 222], [1, 222]]
    pair = source()
    pair[1]["text"] = "another input"
    with pytest.raises(ValueError):
        infer.options(pair, prompt, lambda x: [1], [222, 223])
    with pytest.raises(ValueError):
        infer.options(source(), prompt, lambda x: [3] * 160, [222, 223])


def post():
    return {
        name: np.asarray([[0.1, 0.3, 0.3, 0.1, 0.2], [0.05, 0.04, 0.01, 0.1, 0.8]])
        for name in infer.MODELS
    }


def test_nonoracle_projection_only_needs_marginals():
    probabilities = post()
    settings = infer.assignments(probabilities, 0)
    assert {k for k in settings} == set(infer.ARMS) - {"oracle"}
    assert settings["text"] == (None, None)
    assert settings["hard_wide"] == ("requested", [0.0, 1.0, 0.0, 0.0, 0.0])
    assert settings["randomized_wide"][0] == "randomized"
    assert settings["randomized_wide"][1] == settings["wide.all.32677"][1]
    assert settings["uniform"] == ("requested", [0.2] * 5)
    assert infer.assignments(probabilities, 1)["hard_wide"][1] == [0, 0, 0, 0, 1.0]
    probabilities[infer.MODELS[0]][0, 0] = -1.0
    with pytest.raises(ValueError):
        infer.assignments(probabilities, 0)
    with pytest.raises(ValueError):
        infer.assignments({}, 0)


def test_request_identity_is_exact_and_excludes_role_and_truth():
    made = make()
    assert infer.request(made, (None, None)) == {
        "ids": [7, 6],
        "answers": made["answers"],
        "study": None,
        "weights": None,
    }
    controls = infer.assignments(post(), 0)
    a = infer.request(made, controls["wide.all.32677"])
    b = infer.request(made, controls["randomized_wide"])
    assert infer.key(a) != infer.key(b)
    assert infer.key(a) == infer.key(infer.request(made, controls["pitch_level_clock"]))
    assert infer.key(a) != infer.key(a | {"weights": [0, 1, 0, 0, 0]})


def test_score_and_generate_use_identical_prompt_and_slots(monkeypatch):
    known = {}

    def score(model, ids, answers, pad, bridge=None, slots=None):
        known["score"] = (ids, bridge, slots)
        assert answers.tolist() == [[98, 222], [121, 222]]
        return np.array([-0.15, -0.25])

    def generate(ids, pad, stops, max_tokens, bridge=None, slots=None):
        known["generate"] = (ids, bridge, slots)
        assert slots.shape == (1, 5) and torch.isclose(slots.sum(), torch.tensor(1.0))
        assert max_tokens == 40 and stops == [222, 223]
        return [77, 222], 0.1, 0.2

    monkeypatch.setattr(infer, "score_answers", score)
    case = infer.request(make(), infer.assignments(post(), 1)["hard_wide"])
    result = infer.generate(
        SimpleNamespace(generate=generate), {"requested": object()}, case, [222, 223]
    )
    assert all(left is right for left, right in zip(known["score"], known["generate"], strict=True))
    assert result["tokens"] == [77, 222] and result["scores"] == [-0.15, -0.25]


def test_ledger_terminal_failures_and_resume(tmp_path):
    counts = []
    case = infer.request(make(), (None, None))

    def fail(item):
        counts.append(item)
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        infer.submit(tmp_path, case, "trial", fail, [222, 223])
    assert infer.submit(tmp_path, case, "trial", fail, [222, 223]) == {"failure": "interrupted"}
    assert len(counts) == 1
    with pytest.raises(ValueError):
        infer.submit(tmp_path, case, "changed", fail, [222, 223])
    ok = {"scores": [-1.0, -2.0], "tokens": [4, 222]}
    other = case | {"ids": [45]}
    assert infer.submit(tmp_path, other, "trial", lambda _: ok, [222, 223]) == ok
    assert infer.submit(tmp_path, other, "trial", None, [222, 223]) == ok
    assert len(counts) == 1
    receipt = tmp_path / (infer.key(other) + ".json")
    record = json.loads(receipt.read_text())
    record["payload"]["scores"][0] -= 1
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        infer.submit(tmp_path, other, "trial", None, [222, 223])


@pytest.mark.parametrize(
    "scores,tokens",
    [
        ([0.1, -1.0], [1, 222]),
        ([np.nan, -2.0], [1, 222]),
        ([-1.0], [1, 222]),
        ([-1.0, -2.0], []),
        ([-1.0, -2.0], [3]),
        ([-1.0, -2.0], [222, 3, 223]),
        ([-1.0, -2.0], [None, 222]),
        ([-1.0, -2.0], [1] * 40 + [222]),
    ],
)
def test_short_nonstopped_or_corrupt_outputs_cannot_be_sealed(scores, tokens):
    with pytest.raises(ValueError):
        infer.validate({"scores": scores, "tokens": tokens}, [222, 223])


def test_unfinished_ledger_does_not_silently_turn_into_a_record(tmp_path):
    case = infer.request(make(), (None, None))
    with pytest.raises(ValueError):
        infer.submit(tmp_path, case, "trial", None, [222, 223])
    assert not list(tmp_path.iterdir())
    infer.validate({"tokens": [222], "scores": [-1.0, -1.0]}, [222, 223])
    infer.validate({"tokens": [1] * 40, "scores": [-1.0, -1.0]}, [222, 223])
