import numpy as np
import pytest

from scripts import v6_voice_wiring as study


def panel():
    rows = []
    for speaker in ("s1", "s2"):
        for text in ("one", "two", "three"):
            for label, action in study.ACTIONS.items():
                rows.append(
                    {
                        "speaker": speaker,
                        "pair_id": speaker + text,
                        "script_id": text,
                        "script_text": text,
                        "history": [],
                        "allowed_action": action,
                        "delivery": label,
                        "split": "train",
                        "audio_path": f"{speaker}-{text}-{label}.wav",
                    }
                )
    return rows


def test_no_crossovers_in_either_slot_or_script():
    rows = panel()[::-1]
    pairs = study.design(rows)
    assert (len(pairs), len({i for pair in pairs for i in pair})) == (6, 12)
    for (a, b), fit in zip(pairs, study.folds(rows, pairs), strict=True):
        assert rows[a]["delivery"] == "tentative"
        assert rows[b]["delivery"] == "firm"
        assert len(fit) == 4
        for i in fit:
            assert rows[i]["speaker"] != rows[a]["speaker"]
            assert rows[i]["script_text"] != rows[a]["script_text"]


@pytest.mark.parametrize(
    "problem", ["script_text", "history", "split", "delivery", "audio_path"]
)
def test_reject_leaky_pairs(problem):
    rows = panel()
    rows[0][problem] = (
        rows[-1][problem] if problem not in ("split", "history") else "unexpected"
    )
    with pytest.raises(ValueError):
        study.design(rows)


def test_leave_both_out_fits_do_not_use_the_held_slot_or_wording():
    rows = panel()
    pairs = study.design(rows)
    x = np.array([[r["delivery"] == "tentative", 1] for r in rows], dtype=float)
    out = study.crossed(rows, pairs, x)
    assert study.accuracy(pairs, out)["strict_both"] == 6
    changed = x.copy()
    a, b = pairs[0]
    changed[
        [
            i
            for i in range(len(x))
            if i not in {a, b}
            and (
                rows[i]["script_id"] == rows[a]["script_id"]
                or rows[i]["speaker"] == rows[a]["speaker"]
            )
        ]
    ] *= 901
    np.testing.assert_allclose(study.crossed(rows, pairs, changed)[[a, b]], out[[a, b]])
    flat = study.accuracy(pairs, study.crossed(rows, pairs, np.ones_like(x)))
    assert flat["ties"] == 6 and flat["rank"] == 0.5 and flat["strict_both"] == 0


def test_early_windows_have_equal_level_and_length_and_ignore_silence():
    signal = np.arange(40 * 320, dtype="f") % 5 * 0.08
    quiet = np.zeros(16000, dtype="f")
    x = np.r_[quiet, signal, quiet]
    y = np.r_[signal * 0.5, quiet, quiet]
    a = study.windows(x)
    b = study.windows(y)
    np.testing.assert_allclose(a["active800"], b["active800"], atol=1e-6)
    assert len(a["active800"]) == len(a["onset800"]) == 12800
    assert len(a["prefix1600"]) == 25600
    assert np.sqrt(np.mean(a["active800"] ** 2)) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        study.windows(quiet)
    with pytest.raises(ValueError):
        study.windows(quiet * 2 + np.nan)
