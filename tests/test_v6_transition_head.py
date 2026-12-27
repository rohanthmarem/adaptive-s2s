import copy

import numpy as np
import pytest
import torch

from scripts import v6_transition_head as heads


def test_every_logit_depends_only_on_complete_past_ticks():
    torch.manual_seed(26)
    model = heads.Transition(18).eval()
    x = torch.randn(4, 31, 18)
    full = model(x)
    for stop in [1, 4, 7, 12, 17, 30]:
        torch.testing.assert_close(
            model(x[:, :stop]), full[:, :stop], rtol=1.0e-5, atol=1.0e-6
        )
    changed = x.clone()
    changed[1:] *= 11
    torch.testing.assert_close(full[0], model(changed)[0])
    torch.testing.assert_close(model(x[:1]), full[:1])


def test_frame_loss_is_weighted_by_fractional_duration_and_utterance():
    logits = torch.tensor(
        [
            [[2.0, -2.0, 1.0, 2.0], [1.0, 2.0, 4.0, 3.0]],
            [[3.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )
    ref = torch.tensor(
        [
            [[0.04, 0.04, 0.0, 0.0], [0.0, 0.02, 0.0, 0.0]],
            [[0.08, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )
    z = logits.log_softmax(-1)
    expected = -(0.4 * z[0, 0, :2].sum() + 0.2 * z[0, 1, 1] + z[1, 0, 0]) / 2.0
    torch.testing.assert_close(heads.loss(logits, ref), expected)
    logits[1, 1, 1] = 100
    torch.testing.assert_close(heads.loss(logits, ref), expected)
    with pytest.raises(ValueError):
        heads.loss(logits, ref * 0)


def test_equal_corpus_and_actor_scoring_is_not_weighted_by_unit_count():
    rows = [
        {"corpus": "c", "speaker": "a"},
        {"corpus": "c", "speaker": "a"},
        {"corpus": "c", "speaker": "b"},
        {"corpus": "d", "speaker": "z"},
    ]
    assert heads.balance(rows, [0.1, 0.3, 0.0, 0.9]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        heads.balance(rows, [0.1, 0.3])
    with pytest.raises(ValueError):
        heads.balance(rows, [0.1, 0.3, np.nan, 0.4])


def test_readout_learns_and_roundtrips_without_training_identity():
    rng = np.random.default_rng(444)
    x, y = [], []
    for i in range(36):
        labels = np.arange(32) // 8
        x.append(
            torch.from_numpy(
                (np.eye(4)[labels] + rng.normal(0, 0.04, (32, 4))).astype(np.float32)
            )
        )
        y.append(torch.from_numpy(np.eye(4, dtype=np.float32)[labels] * 0.08))
    panel = heads.Examples(x, y)
    before = copy.deepcopy(panel.x)
    fitted = heads.fit(panel, seed=611, epochs=10, batch=12)
    for a, b in zip(panel.x, before, strict=True):
        torch.testing.assert_close(a, b)
    result = heads.probabilities([fitted], panel.x)
    assert len(result) == 36
    assert (
        np.concatenate(result).argmax(1) == torch.cat(y).argmax(1).numpy()
    ).mean() > 0.92
    np.testing.assert_allclose(
        heads.probabilities([fitted], [x[0][:7]])[0], result[0][:7], atol=2e-6
    )
    bad = copy.deepcopy(fitted)
    bad["scale"][0] = 0
    with pytest.raises(ValueError):
        heads.probabilities([bad], panel.x)


def test_stream_keeps_bounded_left_context_and_resets_at_new_utterance():
    torch.manual_seed(99)
    model = heads.Transition(8).eval()
    x = torch.randn(2, 92, 8)
    state = None
    predictions = []
    for block in x.split([1, 13, 7, 71], 1):
        logits, state = model.step(block, state)
        predictions.append(logits)
        assert state.size(1) <= 11
    torch.testing.assert_close(
        torch.cat(predictions, dim=1), model(x), atol=2e-6, rtol=1e-5
    )
    torch.testing.assert_close(model.step(x, None)[0], model(x))
    with pytest.raises(ValueError):
        model.step(x[:1], state)
