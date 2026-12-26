import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_synthesis_contour import SPEAKERS, TEXTS
from synthesis_study import (
    PRIOR_MISSES, PROFILES, RETURNING, SENTENCES, UNSEEN, holdout, key, panel_pairs, select_profile, source_profile,
)


def test_holdout_has_new_text_and_unseen_voices_with_balanced_shuffles():
    assert not set(SENTENCES).intersection(set().union(*TEXTS.values()))
    assert not set(UNSEEN).intersection(set().union(*SPEAKERS.values()))
    assert set(RETURNING).issubset(set().union(*SPEAKERS.values()))
    cases = holdout()
    assert cases == holdout() and len({r["key"] for r in cases}) == 96
    for split in ("unseen", "returning"):
        group = [r for r in cases if r["split"] == split]
        for column in ("text", "voice"):
            for item in {r[column] for r in group}:
                swaps = [r["swap"] for r in group if r[column] == item]
                assert sum(swaps) * 2 == len(swaps)


def test_strength_selection_excludes_new_word_errors_and_never_uses_test_scores():
    assert source_profile("adaptive", 36) == "moderate"
    assert source_profile("adaptive", 37) == "light"
    good = dict(new_whisper_errors=0, mean_opening_st=0.8, positive=95, pairs=96,
                miss_recovered=True, speaker_swaps=0, active_overrange=0)
    scores = {p: good.copy() for p in PROFILES}
    assert select_profile(scores) == ("moderate", True)
    scores["moderate"]["new_whisper_errors"] = 1
    assert select_profile(scores) == ("adaptive", True)
    scores["adaptive"]["miss_recovered"] = False
    assert select_profile(scores) == ("light", True)
    scores["light"]["positive"] = 62
    assert select_profile(scores) == ("light", False)


def test_panel_covers_both_directions_and_prior_and_new_misses_without_manual_selection():
    pairs = panel_pairs({})
    assert len(pairs) == len({case for case, _, _ in pairs}) == 16
    assert all((name, "old_h", "hold_h") in pairs for name in PRIOR_MISSES)
    for suffix in ("h", "u"):
        assert sum(a == "speed_" + suffix and b == "both_" + suffix for _, a, b in pairs[:8]) == 4
    miss = (key(0, "am_puck"), "fixed", "hold_u")
    other = (key(6, "am_puck"), "fixed", "hold_h")
    seeded = panel_pairs({"whisper": [other, miss], "ctc_both_offsets": [miss, other]})
    assert seeded[-2:] == [miss, other]
