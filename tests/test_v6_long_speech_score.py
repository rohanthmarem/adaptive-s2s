import numpy as np
import pytest

from scripts import v6_long_speech_score as score


def panel():
    truth = np.repeat(np.arange(7), 40)
    durations = np.arange(280, dtype=np.int64) * 3200 + 32000
    return truth, durations


def test_balanced_recall_with_abstentions_counted_as_errors():
    truth, n = panel()
    guess = truth.copy()
    guess[:20] = -1
    guess[40:55] = 2
    report = score.summarize(truth, guess, n)
    assert report["errors"] == 20 and report["correct"] == 245 and report["total"] == 280
    assert report["accuracy"] == report["uar"] == 245 / 280
    assert report["confusion"][0][-1] == 20 and report["confusion"][0][0] == 20
    assert report["confusion"][1][2] == 15
    assert report["recall"][score.CLASSES[0]] == 0.5
    assert report["duration_quartiles"][0]["hits"] == 35
    assert sum(q["hits"] for q in report["duration_quartiles"]) == 245
    assert report["weighted_f1"] == pytest.approx(
        (40 / (20 + 40) + 50 / (40 + 25) + 80 / (40 + 55) + 4) / 7
    )


@pytest.mark.parametrize("kind", ["all", "none", "error"])
def test_known_endpoints(kind):
    truth, n = panel()
    pred = {"all": truth, "none": (truth + 1) % 7, "error": truth * 0 - 1}[kind]
    report = score.summarize(truth, pred, n)
    for field in ("accuracy", "uar", "weighted_f1"):
        assert report[field] == float(kind == "all")


@pytest.mark.parametrize(
    "bad",
    [
        "size",
        "labels",
        "guess",
        "errors",
        "dtype",
        "imbalanced",
        "zero",
        "time",
        "shape",
        "too_long",
    ],
)
def test_protocol_rejects_wrong_inputs(bad):
    truth, n = panel()
    pred = truth.copy()
    if bad == "labels":
        truth[0] = -1
    if bad == "size":
        truth = truth[2:]
    if bad == "guess":
        pred[-1] = 7
    if bad == "errors":
        pred[0] = -2
    if bad == "dtype":
        pred = pred.astype(np.float32)
    if bad == "imbalanced":
        truth[25] = 1
    if bad == "zero":
        n[12] = 0
    if bad == "time":
        n = n.astype(float)
    if bad == "too_long":
        n[0] = 1125 * 1280 + 1
    if bad == "shape":
        n = n[:, None]
    with pytest.raises(ValueError):
        score.summarize(truth, pred, n)


def test_strata_and_paired_counts():
    y, _ = panel()
    a = y.copy()
    b = y.copy()
    a[:40] = 1
    b[40:120] = 4
    weights = score.draws(y)
    assert weights.shape == (10000, 280)
    assert (weights >= 0).all()
    for i in range(7):
        assert (weights[:, y == i].sum(axis=1) == 40).all()
    np.testing.assert_array_equal(weights, score.draws(y))
    gains = score.effect(y, a, b, weights)
    assert gains["wins"] == 80 and gains["losses"] == 40 and gains["ties"] == 160
    assert gains["interval"] == [40 / 280, 40 / 280]
    assert gains["delta"] == 40 / 280
    flip = score.effect(y, b, a, weights)
    assert flip["delta"] == -gains["delta"]


def test_equal_accuracy_can_have_wide_paired_interval():
    y, _ = panel()
    a = y.copy()
    b = y.copy()
    a[::2] = (a[::2] + 1) % 7
    b[1::2] = (b[1::2] + 1) % 7
    weights = score.draws(y)
    diff = score.effect(y, a, b, weights)
    same = score.effect(y, a, a, weights)
    assert diff["delta"] == same["delta"] == 0
    assert diff["interval"][0] < 0 < diff["interval"][1]
    assert same["interval"] == [0, 0]


def test_all_seeds_required_even_for_perfect_mean():
    y, n = panel()
    samples = {name: np.zeros((280, 3, 8), np.float32) for name in score.job.ARMS}
    shifted = (y + 1) % 7
    for name, x in samples.items():
        target = y if name == "gated" else shifted
        index = [score.job.AFFECT_LABELS.index(score.CLASSES[j]) for j in target]
        x[np.arange(280), :, index] = 3
    samples["prior"] = np.eye(7)[y]
    pub = {"abstain": np.full_like(y, -1)}
    r = score.compare(samples, y, n, pub)
    assert r["screen"]["passed"]
    assert r["effects"]["gated_minus_small"]["delta"] == 1
    assert r["effects"]["gated_minus_" + score.job.PRIOR]["delta"] == 0
    assert r["published"]["abstain"]["accuracy"] == 0
    samples["gated"][:, 0] = samples["wide"][:, 0]
    second = score.compare(samples, y, n, pub)
    assert not second["screen"]["passed"]
    assert second["screen"]["seed_deltas"] == [0, 1, 1]
    assert second["local"]["gated"]["accuracy"] == 1
    assert second["effects"]["gated_minus_wide"]["interval"] == [1, 1]


@pytest.mark.parametrize(
    "delta,low,seeds,valid",
    [
        (0.05, 0.01, [0.1] * 3, True),
        (0.049, 0.01, [0.1] * 3, False),
        (0.05, 0, [0.1] * 3, False),
        (0.05, 0.01, [0.1, 0, 0.1], False),
        (0.1, -0.05, [0.1] * 3, False),
    ],
)
def test_screen_thresholds(delta, low, seeds, valid):
    out = score.screen({"delta": delta, "interval": [low, 0.25]}, seeds)
    assert out["passed"] is valid


def test_frozen_before_labels(monkeypatch):
    def changed():
        raise ValueError("Changed prediction receipt")

    def forbidden(*a, **kw):
        pytest.fail("labels accessed before verification")

    monkeypatch.setattr(score.job, "frozen", changed)
    monkeypatch.setattr(score.data.vab, "observed", forbidden)
    monkeypatch.setattr(score.data.vab, "verify_files", forbidden)
    with pytest.raises(ValueError, match="receipt"):
        score.score()
