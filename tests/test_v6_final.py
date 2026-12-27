import copy
import math

import pytest

from scripts import v6_final as run


def family(name, score):
    rows = {}
    for seed in (17, 29, 43):
        rows[f"{name}_{seed}"] = {
            "seed": seed,
            "params": 9773265,
            "cremad": score,
            "ravdess": score,
            "WA": score,
            "CE": 0.9 if seed != 29 else 0.8,
            "majority": 0.1,
            "neutral_fp": 0.21,
            "nonneutral_recall": 0.6,
            "vote_ce": 0.77,
            "sha256": str(seed) * 32,
        }
    return rows


def test_decision_ignores_better_pilots_and_rejects_tampering():
    groups = {
        name: family(name, score)
        for name, score in (("winner", 0.72), ("other", 0.71), ("pilot", 0.89))
    }
    del groups["pilot"]["pilot_43"]
    arms = run.rank(groups)
    data = {"phase": "development", "leading_family": "winner", "families": arms}
    assert run.decision(data) == "winner_29"
    for change in ("phase", "leading_family", "mean", "seed"):
        bad = copy.deepcopy(data)
        if change == "mean":
            bad["families"]["winner"]["mean"]["WA"] = 0.999
        elif change == "seed":
            bad["families"]["winner"]["runs"]["winner_17"]["cremad"] = math.nan
        else:
            bad[change] = "test"
        with pytest.raises(ValueError):
            run.decision(bad)


def test_both_mean_and_worst_corpus_must_pass():
    reference = {"cremad": 0.55, "ravdess": 0.68}
    assert run.gate({"cremad": 0.72, "ravdess": 0.68}, reference)["pass"]
    assert not run.gate({"cremad": 0.55, "ravdess": 0.68}, reference)["pass"]
    assert not run.gate({"cremad": 0.85, "ravdess": 0.65}, reference)["pass"]


def test_lock_is_one_way_even_if_recomputed_with_another_winner(tmp_path):
    path = tmp_path / "frozen.json"
    run.lock(path, {"name": "A"})
    run.lock(path, {"name": "A"})
    with pytest.raises(ValueError):
        run.lock(path, {"name": "B"})
    assert run.read(path) == {"name": "A"}


def test_invalid_control_training_never_counts_as_label_only():
    base = {
        "frozen_layers": 3,
        "teacher_weight": 1.5,
        "oof_weight": 0.35,
        "init": "init.pt",
        "rehearsal": "rehearsal.npz",
        "lr": 0.00038,
    }
    control = dict(
        base, frozen_layers=0, teacher_weight=0, oof_weight=0, init=None, rehearsal=None
    )
    run.check_labels(base, control)
    for key in (
        "init",
        "rehearsal",
        "teacher_weight",
        "oof_weight",
        "frozen_layers",
        "lr",
    ):
        with pytest.raises(ValueError):
            run.check_labels(
                base, dict(control, **{key: base[key] if key != "lr" else 0.3})
            )
