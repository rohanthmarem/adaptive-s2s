import numpy as np
import pytest

from scripts import v6_firm_features as features
from scripts import v6_firm_source as source


def example():
    rows = source.examples()
    return rows, [x["text"] for x in rows]


def test_all_public_synthesis_words_counted():
    rows, hyp = example()
    base, a = features.fidelity(rows, hyp)
    assert base["exact"] == 58 and base["pairs_both_exact"] == 26
    assert base["pass"] and a.all() and base["wer"] == 0
    hyp[0] = hyp[1] = "no"
    hyp[3] = ""
    out, a = features.fidelity(rows, hyp)
    assert out["pairs_both_exact"] == 24
    assert out["pairs_same_asr"] == 25
    assert out["exact"] == 55 and out["errors"] == sum(
        len(features.words(rows[j]["text"])) for j in [0, 1, 3]
    )
    assert out["slices"]["override"]["n"] == 6
    assert a.sum() == 55
    failed, mask = features.fidelity(rows, [""] * 58)
    assert not failed["pass"] and not mask.any() and failed["wer"] == 1
    assert features.words("I’m OK. You're o-k, 32!") == ["im", "ok", "youre", "o", "k", "32"]


def test_levenshtein_word_distance():
    assert features.errors(["a", "b", "c"], ["b", "d", "a", "c"]) == 3
    assert features.errors([], ["a"]) == features.errors(["x"], []) == 1
    assert features.errors([], []) == 0
    assert features.errors(["aa", "ab"], ["bb", "ab"]) == 1


@pytest.mark.parametrize(
    "kind", ["truncated", "nontext", "wrongorder", "different", "override", "split", "voice"]
)
def test_incomplete_or_unmatched_synthesis_rejected(kind):
    rows, hyp = example()
    if kind == "truncated":
        hyp.pop()
    if kind == "nontext":
        hyp[0] = None
    if kind == "wrongorder":
        rows[1], rows[2] = rows[2], rows[1]
    if kind == "different":
        rows[1]["text"] += "!"
    if kind == "override":
        rows[3]["override"] = True
    if kind == "split":
        rows[0]["split"] = "val"
    if kind == "voice":
        rows[1]["speaker"] = "Vivian"
    with pytest.raises(ValueError):
        features.fidelity(rows, hyp)


def test_public_pair_inventory_is_tentative_then_firm_and_override_separated():
    train, val, plain = features.layout(source.examples())
    assert train.shape == (24, 2) and val.shape == (2, 2)
    assert np.array_equal(np.sort(train.ravel()), np.arange(48))
    assert val.tolist() == [[49, 48], [51, 50]] and train[0].tolist() == [1, 0]
    assert plain.tolist() == list(range(52, 58))


def test_contour_counts_active_voiced_and_empty_and_tracks_reversal():
    x = np.zeros((16, 42))
    x[:8, 33] = np.arange(1, 9)
    x[:8, 36] = 1
    x[:, 32] = -np.arange(16)
    active = np.r_[np.ones(8), np.zeros(8)].astype(bool)
    z = features.contour(x, active)
    assert z.shape == (7,)
    assert z == pytest.approx([0.5, 0.5, 6, 4, -6, -4, np.log(4)])
    assert features.contour(x[::-1], active[::-1])[2] == -6
    assert np.isfinite(features.contour(np.zeros((4, 42)), np.zeros(4, bool))).all()
    with pytest.raises(ValueError):
        features.contour(x, np.zeros(15, bool))


def test_feature_contract_drops_partial_tick_but_no_complete_tick():
    waves = [np.arange(1280 * 3 + 123, dtype=np.float32) / 20000, np.ones(2560, np.float32) * 0.1]
    batch = features.basis(waves)
    assert batch["length"].tolist() == [3, 2]
    assert batch["frames"].shape == (20, 42)
    vectors = features.baselines(batch, waves)
    assert {k: v.shape for k, v in vectors.items()} == {
        "duration": (2, 1),
        "pitch_level_clock": (2, 9),
        "contour": (2, 16),
        "causal42": (2, 168),
    }
    assert np.array_equal(vectors["duration"][:, 0], [3, 2])
    assert np.allclose(vectors["contour"][:, :9], vectors["pitch_level_clock"])
    assert np.isfinite(vectors["contour"]).all()
    for bad in [np.zeros(1279), np.ones((1280, 2)), np.full(2560, np.nan)]:
        with pytest.raises(ValueError):
            features.basis([bad])


def test_rank_inputs_cover_all_registered_arms_without_test_rows():
    x = np.arange(58 * 4, dtype=float).reshape(58, 4)
    fake = {
        k: x.copy()
        for k in [*features.ARMS, "duration", "pitch_level_clock", "contour", "causal42"]
    }
    states = features.train_heads(fake)
    assert list(states) == features.SPEC["features"]["ablations"][1:]
    for value in fake.values():
        value[48:] *= -100
    revised = features.train_heads(fake)
    for arm, head in states.items():
        assert all(np.array_equal(v, revised[arm][key]) for key, v in head.items())
    preds = features.predict(fake, states)
    assert preds.shape == (58, 14) and np.all(preds[:, 0] == 0)
    with pytest.raises(ValueError):
        features.train_heads({k: v[:56] for k, v in fake.items()})
