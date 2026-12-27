import numpy as np
import pytest
import torch

from adaptive_s2s.continuous_events import CueHead
from scripts.v6_continuous_train import (
    Track,
    batches,
    evaluate,
    fit,
    normalize,
    team_ap,
    validation_score,
)


def records():
    generator = np.random.default_rng(5)
    result = []
    for i, n in enumerate((11, 163, 192, 227, 64, 465)):
        x = generator.normal(size=(n, 6))
        y = np.column_stack((x[:, 0] > 0, x[:, 1] > 0.5)).astype("i1")
        y[:3, 0] = -1
        x[:, 2:4] = 0
        x[2:, 2:4] = x[:-2, :2]
        result.append(Track(str(i), str(i % 2), x.astype(np.float16), y))
    return result


def test_batched_convolution_matches_whole_speech_at_recording_edges():
    rec = records()
    rng = np.random.default_rng(7)
    net = CueHead(6, "temporal", 8).eval()
    normalize(net, rec)
    truth = np.vstack([r.hidden for r in rec])
    np.testing.assert_allclose(net.center, truth.astype(np.float64).mean(0), atol=1e-6)
    np.testing.assert_allclose(net.scale, truth.astype(np.float64).std(0), atol=1e-6)
    with torch.no_grad():
        direct = torch.cat(
            [net(torch.tensor(t.hidden).float()[None])[0, 2:] for t in rec]
        )
        labels = np.vstack([t.target[:-2] for t in rec])
        expected = torch.cat((direct, torch.from_numpy(labels)), 1)
        steps = []
        for x, y, valid in batches(rec, rng, batch_size=3):
            score = net(x, valid)
            keep = (y >= 0).any(-1)
            assert (valid | ~keep).all()
            steps.append(torch.cat((score[keep], y[keep]), 1))

    def sort(a):
        return a[a[:, 0].argsort()]

    torch.testing.assert_close(
        sort(torch.cat(steps)), sort(expected), atol=2e-6, rtol=1e-5
    )


def test_per_team_average_invariant_to_extra_meetings_in_one_team():
    y = np.array([[0, 0], [1, 1]])
    rows = [("a", y, y), ("b", y, 1 - y)]
    basic = team_ap(rows)
    repeat = team_ap([*rows, rows[0], rows[0]])
    assert basic == repeat and validation_score(repeat) == 0.75
    with pytest.raises(ValueError):
        team_ap([("a", y * 0, y)])


def test_control_does_not_see_extra_tail_labels():
    tracks = records()

    def native(h):
        return h[..., :2]

    scored = evaluate(native, tracks, lag=0)
    for tr, (_, y, p) in zip(tracks, scored, strict=True):
        assert len(y) == len(p) == len(tr.target) - 2
        np.testing.assert_allclose(
            p, torch.sigmoid(torch.tensor(tr.hidden[:-2, :2]).float()), atol=1e-6
        )


def test_small_fit_is_repeatable_and_selects_development_epoch():
    source = records()

    def run():
        return fit("linear", source[:4], source[4:], epochs=3)

    first, log = run()
    second, other = run()
    assert log == other
    assert log["selected_epoch"] == 1 + np.argmax(log["scores"])
    assert len(log["thresholds"]) == 2
    assert log["scores"][-1] > log["scores"][0]
    for k, v in first.state_dict().items():
        assert torch.equal(v, second.state_dict()[k])
