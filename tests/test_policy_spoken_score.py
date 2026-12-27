import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_spoken_score import (
    REGIONS, Target, choose, edit_distance, evaluate, first_sentence, normalize, paired, report, score, sign_flip, words,
)


def test_strict_whole_answer_and_first_assertion_are_different_measures():
    ref = Target("who", "Dr. Ada Lovelace", ("Ada Lovelace",))
    assert score("Dr Ada Lovelace!", ref)["canonical_exact"]
    assert score("Ada Lovelace.", ref)["alias_exact"]
    short = score("It was Dr. Ada Lovelace. She was a mathematician.", ref)
    assert short["first_hit"] and not short["alias_exact"]
    afterthought = score("Sorry. Ada Lovelace.", ref)
    assert afterthought["anywhere_hit"] and not afterthought["first_hit"]
    assert first_sentence("The U.S. Navy. End.") == "The U.S. Navy."
    assert normalize("THE   Great—Wall.") == "great wall"
    assert not score("Lady Ada Lovelaces", ref)["anywhere_hit"]


@pytest.mark.parametrize("reply", [
    "No, definitely not 1991.", "1991? Could be.", "1991 or 1992.",
    "Maybe 1991.", "In 1991. It was founded in 1992.", "Around 1990-1991.",
    "I don’t know, possibly 1991.", "1991. emphasis=w8", "1991 <|content_text|>",
    "1991. Never.", "1991/92", "1991 but that depends.",
])
def test_mentioned_year_cannot_win_with_a_conflict_or_tag(reply):
    result = score(reply, Target("year", "1991", ()))
    assert result["anywhere_hit"] and not result["first_hit"]


def test_digits_not_substrings_and_only_reviewed_counts():
    ref = Target("count", "pair", ("one pair", "2", "two"))
    for good in ("Two wings.", "A pair of wings.", "2", "One pair."):
        assert score(good, ref)["first_hit"]
    for bad in ("Two pairs.", "Twos.", "Twenty two.", "2.5", "12", "1 or 2", "Two hundred."):
        assert not score(bad, ref)["first_hit"]
    assert score("seventy-eight years", Target("count", "78", ("seventy eight",)))["first_hit"]


def test_counterfactuals_are_paired_and_group_matched():
    refs = [
        Target("entity", "Mercury", ()),
        Target("entity", "Venus", ()),
        Target("entity", "Mars", ()),
        Target("year", "1924", ()),
    ]
    wrong = score("Venus", refs[0], refs)
    assert wrong["counterfactual_pairs"] == 2 and wrong["counterfactual_hits"] == 1
    mixed = score("Mercury and Venus", refs[0], refs)
    assert mixed["multiple"] and not mixed["first_hit"] and not mixed["counterfactual_hits"]
    assert score("Venus and Mars", refs[0], refs)["counterfactual_hits"] == 0
    assert score("1924", refs[0], refs)["counterfactual_hits"] == 0


def test_declines_do_not_poison_attempt_counts():
    ref = Target("entity", "red", ())
    silence = score("  ", ref)
    assert silence["nonresponse"] and not silence["unmatched_attempt"]
    decline = score("I don't know.", ref)
    assert decline["abstention"] and not decline["unmatched_attempt"] and not decline["nonresponse"]
    assert score("Blue.", ref)["unmatched_attempt"]
    assert not score("infrared", ref)["first_hit"]


def test_comparison_is_by_question_and_paired_across_regions():
    rows = [
        {"row": i, "key": f"{i}/{r}", "arm": a, "hit": int(a == "left")}
        for i in range(3) for r in REGIONS for a in ("left", "right")
    ]
    result = paired(rows, "left", "right", "hit", {"n": 1000, "seed": 41})
    assert result["delta"] == 1.0 and result["ci95"] == [1.0, 1.0] and result["gained"] == 9
    assert result["p_sign_flip"] == 0.25 and result["questions"] == 3
    assert sign_flip([2, 1, -3, 0]) == 1.0
    with pytest.raises(ValueError, match="Incomplete"):
        paired(rows[:-1], "left", "right", "hit", {"n": 100, "seed": 13})
    with pytest.raises(ValueError, match="clusters"):
        paired(rows[:-2], "left", "right", "hit", {"n": 100, "seed": 13})


def test_pairing_nonresponses_and_review_mask():
    panel = [{"row": 0, "group": "entity", "speakers": {r: 0 for r in REGIONS}}]
    prompts = [{"prompt": "Where is that?", "reference": "Florida"}]
    inputs = {f"0/{r}": {"heard": "where is that"} for r in REGIONS}
    arms = ["text", "guarded", "anchored", "compact"]
    rows = [
        {"key": k, "arm": a, "reply": "Florida" if a in ("text", "anchored") else "",
         "capped": False, "source": "model"}
        for k in inputs for a in arms
    ]
    graded, blind = evaluate(panel, prompts, {}, inputs, rows, arms)
    assert choose(graded) == "anchored"
    assert len(blind) == 2 and all(len(r) == 4 for r in blind.values())
    scores = report(graded, arms, {"n": 200, "seed": 23}, {k: "C" if v[-1] else "E" for k, v in blind.items()})
    assert scores["arms"]["compact"]["nonresponse"] == 3
    assert scores["arms"]["anchored"]["review_C"] == 3
    assert scores["asr"]["exact"] == 3
    with pytest.raises(ValueError, match="audit"):
        report(graded, arms, {"n": 200, "seed": 23}, {})
    with pytest.raises(ValueError, match="repeated"):
        evaluate(panel, prompts, {}, inputs, rows + [rows[0]], arms)
    with pytest.raises(ValueError, match="Missing"):
        evaluate(panel, prompts, {}, inputs, rows[:-1], arms)
    with pytest.raises(ValueError, match="Unpaired"):
        evaluate(panel, prompts, {}, {}, rows, arms)


def test_break_ties_on_unmatched_then_lost_replies_then_preservation():
    def one(arm, wrong=0, silent=0):
        return {"arm": arm, "first_hit": False, "unmatched_attempt": wrong, "nonresponse": silent}

    assert choose([one("compact"), one("anchored")]) == "anchored"
    assert choose([one("compact"), one("anchored", silent=1)]) == "compact"
    assert choose([one("compact", wrong=1), one("anchored", silent=1)]) == "anchored"
    assert edit_distance(words("Where’s the ship?"), words("Where's ship.")) == 1
