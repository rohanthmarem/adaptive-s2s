import numpy as np
import pytest

from scripts.v6_turn_semantics import combine, crossfit, logit, pool_oof


def test_bounded_logit_keeps_the_intercept_and_rejects_reversed_evidence():
    x = np.array([[0.], [0.], [1.], [1.], [1.]])
    y = np.array([1., 1., 1., 0., 0.])
    free = logit(x, y, 1., positive=False)
    assert free[0] < 0
    bounded = logit(x, y, 1., positive=True)
    np.testing.assert_allclose(bounded, [0., np.log(3 / 2)], atol=1e-5)
    with pytest.raises(ValueError):
        logit(x, np.ones(5), 1., positive=True)


def test_conditional_choice_never_sees_unrelated_targets():
    labels = np.array([[0, 0, 1], [1, 1, 0], [2, 4, -1], [0, 0, 0], [1, 2, 1]])
    base = np.arange(15).reshape(5, 3) / 10
    dev = 2 * base
    model, posterior = pool_oof([base], labels, [dev])
    changed = base.copy()
    changed[2, 1:] = 1000
    new, test = pool_oof([changed], labels, [dev])
    np.testing.assert_allclose(new, model)
    np.testing.assert_allclose(test, posterior)
    assert model.shape == (2, 3)
    assert np.allclose(combine([dev], model), posterior)


def test_out_of_fold_margins_are_independent_of_own_labels():
    x = np.random.default_rng(1).normal(size=(24, 8))
    tests = np.arange(24)
    assignments = [(tests[:12], tests[12:]), (tests[12:], tests[:12])]
    data = np.tile([[0, 0, 1], [1, 1, 0], [2, 3, -1]], (8, 1))
    initial = crossfit(x, data, assignments)
    data[:12] = data[:12][::-1]
    altered = crossfit(x, data, assignments)
    np.testing.assert_array_equal(initial[:12], altered[:12])
    assert not np.allclose(initial[12:], altered[12:])
    for bad in (assignments[:1], assignments * 2, [(tests[:12], tests)]):
        with pytest.raises(ValueError):
            crossfit(x, data, bad)


def test_remove_history_preserves_current_utterance():
    from scripts.v6_turn_semantics import branches_for

    margin = np.arange(3, dtype=float)[:, None].repeat(3, -1)
    original = {"current": margin, "prior_and_current": margin + 3}
    baseline = {"full": {"dev": margin + 6, "history_exact": margin + 9, "exact": margin + 12}}
    config = ("full", ["current", "prior_and_current"])
    order = [1, 0, 2]
    regular = branches_for(config, original, baseline, order, "dev")
    shuffled = branches_for(config, original, baseline, order, "history_exact")
    speech = branches_for(config, original, baseline, order, "exact")
    np.testing.assert_array_equal(regular, [margin + 6, margin, margin + 3])
    np.testing.assert_array_equal(shuffled, [margin + 9, margin, margin[order] + 3])
    np.testing.assert_array_equal(speech, [margin + 12, margin, margin + 3])
    with pytest.raises(ValueError):
        branches_for(config, original, baseline, [1, 1, 1], "history_exact")


def test_same_prior_expert_cannot_vary_for_identical_prompts():
    from scripts.v6_turn_semantics import validate_donors

    dev = [{"text": "yes", "role": "A", "dialogue": str(i)} for i in range(3)]
    assert validate_donors(dev, [1, 0, 2]) == 2
    for field in ("text", "role", "dialogue"):
        changed = [dict(r) for r in dev]
        changed[1][field] = "0"
        with pytest.raises(ValueError):
            validate_donors(changed, [1, 0, 2])
