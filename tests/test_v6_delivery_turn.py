import numpy as np
import pytest
import torch

from scripts import v6_delivery_turn as turn


class Vocab:
    all_special_ids = (12, 13)

    def decode(self, ids, **kwargs):
        return "Please go ahead." if ids else ""


class Model:
    def __init__(self, output):
        self.output = output
        self.sent = []

    def generate(self, prompt, pad, stops, limit, **features):
        self.sent.append((prompt, pad, stops, limit, features))
        return self.output, 0.012, 0.092


def render(**args):
    user = args["user_text"]
    assert user == "please"
    assert args["history"] == []
    start, pad, end = turn.data.FROZEN["audio_start_pad_end"]
    n = args["num_audio_tokens"]
    return [10] + ([start] + [pad] * n + [end] if n else []) + [25]


@pytest.mark.parametrize("mode", turn.MODES)
def test_audio_embedding_path_keeps_the_text_and_does_not_add_labels(mode):
    dist = np.array([0.1, 0.5, 0.25, 0.05, 0.1])
    tables = {"requested": "good", "randomized": "other"}
    model = Model([8, 9, 13])

    def hear(wave):
        assert mode not in ("text", "uniform") and len(wave) == 1500
        return dist

    output = turn.decide(
        np.ones(1500, np.float32), " please ", mode, hear, tables, render, Vocab(), [12, 13], model
    )
    assert output["text"] == "Please go ahead." and output["speakable"]
    assert output["generated_count"] == 3 and output["first_token_seconds"] == 0.012
    prompt, pad, stops, limit, features = model.sent[0]
    assert pad == turn.data.FROZEN["pad"] and limit == 40 and stops == [12, 13]
    if mode == "text":
        assert features == {} and output["slots"] == 0 and output["weights"] is None
        assert prompt.tolist() == [[10, 25]]
    else:
        expected = {"uniform": np.ones(5) / 5, "hard": np.eye(5)[1]}.get(mode, dist)
        assert features["bridge"] == tables["randomized" if mode == "randomized" else "requested"]
        assert features["slots"].dtype == torch.float32 and features["slots"].shape == (1, 5)
        np.testing.assert_allclose(features["slots"][0], expected)
        assert output["slots"] == 8 and prompt.tolist()[0].count(248076) == 8
        assert output["ignored_tail_samples"] == (0 if mode == "uniform" else 220)


@pytest.mark.parametrize(
    "values", [[0.5, 0.5], [1, 2, 0, 0, 0], [-1, 2, 0, 0, 0], [float("nan")] * 5]
)
def test_invalid_posterior_is_not_sent_to_language_model(values):
    model = Model([8, 13])
    with pytest.raises(ValueError):
        turn.decide(
            np.ones(1600, np.float32),
            "please",
            "audio",
            lambda wave: np.array(values),
            {"requested": None},
            render,
            Vocab(),
            [12, 13],
            model,
        )
    assert model.sent == []


def test_incomplete_replies_cannot_reach_synthesis():
    model = Model([8] * 40)
    output = turn.decide(
        np.ones(1600, np.float32), "please", "text", None, {}, render, Vocab(), [12, 13], model
    )
    assert output["limited"] and not output["speakable"]
    with pytest.raises(ValueError):
        turn.decide(
            np.ones(1600, np.float32),
            "please",
            "text",
            None,
            {},
            lambda **kw: [2] * 400,
            Vocab(),
            [12, 13],
            model,
        )
    assert len(model.sent) == 1
