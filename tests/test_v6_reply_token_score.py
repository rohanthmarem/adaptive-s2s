from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_reply_token as rt
from scripts import v6_reply_token_score as report
from scripts.reasoning_direct_store import encode


class Vocab:
    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(map(chr, ids))


def ids(s):
    return list(map(ord, s))


def sample(text, arm, finish="stop"):
    tokens = ids(text)
    terminal = {"stop": rt.STOPS[0], "cap": None, "reserved": rt.VOCAB-1}[finish]
    steps = len(tokens) + int(terminal is not None)
    if arm in ("text", "p40"):
        events = {"disabled": steps}
    else:
        events = {"adjusted": min(len(tokens), rt.LIMIT), "changes": 0}
        if len(tokens) >= rt.LIMIT:
            events["late"] = steps - rt.LIMIT
        else:
            events["reserved"] = 1
    return {"ids": tokens, "finish": finish, "terminal": terminal, "code": None if arm == "text" else 0,
            "events": events, "first_s": .3, "total_s": .4, "prepare_s": .005, "head_s": .06}


def fixture(n=10):
    rows, refs, free, forced, answers = [], [], [], [], []
    words = ("crimson", "azure")
    for i in range(n):
        match = [i%2, 1-i%2]
        pair = [ids(text) + [rt.STOPS[0]] for text in words]
        rows.append({"context": ids("What is the color"), "donors": [2*((i+1) % n), 2*((i+1) % n)+1]})
        answers.append(match)
        refs.append(pair)
        by_arm, teacher = {}, {}
        for arm in rt.ARMS:
            order = match if arm == "full" else match[::-1] if arm == "donor" else [0, 0]
            by_arm[arm] = [sample(words[k], arm) for k in order]
            teacher[arm] = [[-1., -3.] if k == 0 else [-3., -1.] for k in order]
        heard = [[0, 1, 0], [0, 1, i%2]]
        free.append({"heard": heard, "arms": by_arm})
        forced.append({"heard": heard, "arms": teacher, "native_paths": 4,
                       "native_positions": 2 * sum(map(len, pair))})
    return rows, refs, free, forced, answers


def test_fixed_control_fails_and_matching_outputs_win_only_in_their_own_orientation():
    result = report.score(Vocab(), *fixture())
    full = result["measurements"]["full"]["all"]
    assert full["natural"]["both"] == full["natural"]["assignment"] == 10
    assert full["swapped"]["both"] == full["swapped"]["assignment"] == 0
    assert full["teacher"]["both"] == 10 and full["teacher_swapped"]["each"] == 0
    assert full["post8"]["observed"] == 0
    for arm in ("text", "hard", "soft", "p40"):
        baseline = result["measurements"][arm]["all"]["natural"]
        assert baseline["each_rate"] == .5 and baseline["both"] == 0
        assert baseline["assignment"] == 0 and baseline["assignment_ties"] == 10
    assert result["strata"] == {"eligible": 10, "same_emotion": 10, "same_hard_three": 5, "eligible_donors": 10}
    assert result["full_minus"]["donor"]["natural"]["both"]["low"] == 1
    assert result["diagnostics"]["text"]["timing"]["first_s"]["n"] == 10
    assert result["diagnostics"]["full"]["timing"]["first_s"]["n"] == 20
    assert result["comparison_passed"] and result["raw_increment"]
    assert not any(result[k] for k in ("promotion", "deployment", "correctness_claim", "unseen_voice_claim"))
    assert b"crimson" not in encode(result)


def test_only_naturally_completed_nonempty_turns_count_for_primary():
    inputs = fixture()
    gen = inputs[2]
    gen[0]["arms"]["full"][0] = sample("crimson" + "!"*57, "full", "cap")
    gen[1]["arms"]["full"][1] = sample("crimson", "full", "reserved")
    gen[2]["arms"]["full"][0] = sample("", "full")
    result = report.score(Vocab(), *inputs)
    primary = result["measurements"]["full"]["all"]
    assert primary["natural"]["both"] == 7 and primary["natural"]["observed"] == 17
    assert primary["uncensored"]["both"] == 9
    counts = result["diagnostics"]["full"]
    assert [counts[k] for k in ("nonempty_stop", "cap", "reserved", "empty")] == [17, 1, 1, 1]
    assert counts["cap_rate"] == .05
    assert result["preservation"]["cap_rate_vs_hard"]
    assert not result["preservation"]["repeated_trigram_rate_vs_p40"]
    assert not result["comparison_passed"] and not result["raw_increment"]


def test_rejected_and_missing_donors_remain_misses_without_polluting_eligibility():
    rows, references, generated, forced, assignment = fixture()
    for values in (rows, references, generated, forced):
        values[2] = None
    rows[0]["donors"][1] = None
    generated[0]["arms"]["donor"][1] = None
    forced[0]["arms"]["donor"][1] = None
    result = report.score(Vocab(), rows, references, generated, forced, assignment)
    assert result["measurements"]["full"]["all"]["natural"]["both_rate"] == .9
    assert result["measurements"]["full"]["strata"]["eligible"]["natural"]["both_rate"] == 1
    donor = result["measurements"]["donor"]["all"]
    assert donor["natural"]["observed"] == donor["teacher"]["observed"] == 17
    assert donor["natural"]["missing_pairs"] == 2
    assert result["diagnostics"]["donor"]["no_donor"] == 1
    assert result["strata"]["eligible_donors"] == 8


def test_duplicate_or_reversed_assignment_is_never_silently_fixed():
    rows, refs, free, forced, assignments = fixture(4)
    reversed_answers = [a[::-1] for a in assignments]
    report2 = report.score(Vocab(), rows, refs, free, forced, reversed_answers)
    assert report2["measurements"]["full"]["all"]["natural"]["both"] == 0
    assert report2["measurements"]["donor"]["all"]["natural"]["both"] == 4
    assert not report2["comparison_passed"]
    assignments[0] = [1, 1]
    with pytest.raises(ValueError, match="assignment"):
        report.score(Vocab(), rows, refs, free, forced, assignments)


def test_paired_draws_reuse_same_component_and_have_no_tie_credit():
    draws = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.int64)
    one, zero = report.verdict([.1, .1]), report.verdict([.1, report.EPSILON])
    assert zero["ties"] == 1 and zero["both"] == 0
    assert report.verdict([1., -1.])["assignment_ties"] == 1
    pair = report.paired([one, zero], [zero, one], "both", draws)
    assert pair["wins"] == pair["losses"] == 1 and pair["difference"] == 0
    assert pair["low"] < 0 < pair["high"]
    same = report.paired([one, zero], [one, zero], "both", draws)
    assert same["low"] == same["high"] == 0


def test_inconsistent_matched_control_or_terminal_rejected():
    row, targets, gen, forced = [x[0] for x in fixture(2)[:4]]
    altered = deepcopy(gen)
    altered["arms"]["p40"][0]["ids"][0] = 9
    with pytest.raises(ValueError, match="control_parity"):
        report.validate(row, targets, altered, forced)
    altered = deepcopy(gen)
    altered["arms"]["full"][0]["terminal"] = rt.VOCAB-2
    with pytest.raises(ValueError, match="terminal"):
        report.validate(row, targets, altered, forced)
    forced["arms"]["full"][0][1] = float("nan")
    with pytest.raises(ValueError, match="teacher_result"):
        report.validate(row, targets, gen, forced)


def test_text_checks_distinguish_whole_query_copy_digits_and_repeated_triples():
    assert report.text_overlap("THE blue SKY", "Look at the blue sky now")
    assert not report.text_overlap("the blue", "the bluer")
    assert report.numbers("22:30 and 4.5") == {"22", "30", "4.5"}
    assert report.repeats([1, 2, 1, 2, 1, 2]) == (2, 4)
    assert report.distances([8, 3, 9], [8, 4]) == 2
