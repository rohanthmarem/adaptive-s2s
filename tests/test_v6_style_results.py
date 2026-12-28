from __future__ import annotations

import csv
import io

import numpy as np
import pytest

from scripts import v6_style_join as join
from scripts import v6_style_results as results
from scripts.reasoning_styletalk_fit import key_for, text_hash
from scripts.reasoning_styletalk_model import AXES, NAMES
from scripts.reasoning_styletalk_release import FIELDS, STYLES


def payload(n=2):
    b = io.StringIO()
    writer = csv.DictWriter(b, list(FIELDS) + list(STYLES))
    writer.writeheader()
    for i in range(n):
        writer.writerow(
            dict(
                diag_id="g",
                context="A: Earlier",
                curr_text="B: Now",
                curr_audio_id=f"test/{i}.wav",
                res_text=f"R {i}",
                res_audio_id=f"reply/{i}.wav",
                **{
                    f"{role}_{k}": axis[i]
                    for role in ("curr", "res")
                    for k, axis in zip(NAMES, AXES, strict=True)
                },
            )
        )
    return b.getvalue().encode()


def dialogue(i, n=2, kept=True, polarity=True, novel=False):
    complete = dict.fromkeys(join.ORDERED, 0) if n > 1 else {}
    if kept and n > 1:
        complete["small_soft"] = int(i % 2 == 0)
        complete["wide_soft"] = 1
    correct = {k: v * n for k, v in complete.items()}
    return join.Result(
        str(i),
        n,
        kept,
        complete,
        correct,
        correct,
        {"wide": [(1, 0, 1)] * n} if kept else {},
        polarity,
        "A: Earlier",
        "B: Today" if novel else "B: Now",
        ("Some reply", "Other reply"),
    )


def test_gold_labels_ignore_response_style_and_preserve_join_key():
    source = payload()
    assert results.gold(source) == {
        key_for(f"test/{i}.wav"): ((i, i, i), text_hash(f"R {i}")) for i in range(2)
    }
    raw = source.replace(b"reply/0.wav", b"unused").replace(b"reply/1.wav", b"unused")
    assert results.gold(raw) == results.gold(source)
    assert "earlier" in results.vocabulary(source)
    with pytest.raises(ValueError):
        results.gold(source.replace(b"test/1.wav", b"test/0.wav"))
    with pytest.raises(ValueError):
        results.gold(source.replace(b"neutral", b"unknown"))


def test_raw_denominators_and_unavailable_stay_visible():
    dyads = [dialogue(i, kept=i < 324, polarity=i % 2 == 0, novel=i % 2 != 0) for i in range(342)]
    all_rows = (
        dyads + [dialogue(i, 3) for i in range(18)] + [dialogue(i, 1, i < 110) for i in range(120)]
    )
    result = results.summarize(all_rows, "causal42_soft", results.vocabulary(payload()))
    d = result["dyads"]
    assert d["total"] == 342 and d["kept"] == 324 and d["effective"] == 324
    assert d["arms"]["small_soft"]["both"] == 162
    assert d["arms"]["small_soft"]["correct"] == 324
    assert result["triples"]["arms"]["wide_soft"]["both"] == 18
    assert result["style"]["wide"]["correct"] == [812, 0, 812]
    assert result["style"]["wide"]["available"] == 812
    assert result["singles"] == {"total": 120, "kept": 110}
    assert result["decision"]["passed"] and not result["voice_identity"]
    assert d["effects"]["wide_soft-small_soft"]["wins"] == 162
    assert d["slices"]["emotion_change_only"]["kept"] == 162
    assert d["slices"]["new_current_words"]["kept"] == 162
    assert d["slices"]["known_current_words"]["kept"] == 162
    assert d["arms"]["small_soft"]["accuracy"] == pytest.approx(162 / 342)
    for batch in (all_rows[1:], all_rows[:-1], all_rows[:342] + all_rows[343:]):
        with pytest.raises(ValueError):
            results.summarize(batch, "causal42_soft", set())
    assert (
        results.summarize(all_rows, "causal42_soft", set())["dyads"]["slices"][
            "known_current_words"
        ]["kept"]
        == 0
    )


def test_unavailable_component_weight_is_zero():
    items = [dialogue(i, kept=i < 3) for i in (1, 1, 2, 3)]
    panel = results.panel(items, "timing_soft")
    assert np.isclose(panel["effective"], 9 / 5)
    assert panel["total"] == 4 and panel["kept"] == 3
    assert panel["effects"]["small_soft-timing_soft"]["components"] == 3


@pytest.mark.parametrize(
    "miss", ["output", "input", "model", "graded", "arm", "count", "guard", "lock"]
)
def test_refuse_mismatched_prediction_seals(miss):
    stamp = results.stamp()
    summary = {
        "input": stamp["blind"],
        "predictor": stamp["frozen_decisions"]["predictor"],
        "training_receipt": stamp["fit"],
        "primary": "small_soft",
        "selected": "causal42_soft",
        "graded": False,
        "custody": stamp["custody"],
        "scorer": stamp["files"]["scripts/reasoning_styletalk_blind.py"],
        "predictions": "b" * 64,
        "queries": 812,
        "ranked_queries": 702,
        "option_scores": 1458,
        "coverage_only": 110,
        "arms": sorted(join.ARMS),
        "orders": 1620,
        "primary_orders": 1296,
        "triple_orders": 324,
    }
    guard = {"ok": True, "pin": results.CAPTURE}
    results.match(stamp, summary, guard, "b" * 64)
    if miss == "output":
        summary["predictions"] = "c" * 64
    if miss == "model":
        summary["predictor"] = "d" * 64
    if miss == "input":
        summary["input"] = {}
    if miss == "graded":
        summary["graded"] = True
    if miss == "arm":
        summary["selected"] = "timing_soft"
    if miss == "count":
        summary["queries"] -= 1
    if miss == "guard":
        guard["ok"] = False
    if miss == "lock":
        guard["pin"] = None
    with pytest.raises(ValueError):
        results.match(stamp, summary, guard, "b" * 64)


def test_one_sealed_prediction_per_query_even_if_duplicate_text(tmp_path):
    import json

    from scripts.reasoning_direct_store import file_hash

    path = tmp_path / "predictions.jsonl"
    path.write_text('{"query":"x"}\n{"query":"y"}\n')
    pin = file_hash(path)
    assert results.rows(path, pin, 2) == [{"query": "x"}, {"query": "y"}]
    with pytest.raises(ValueError):
        results.rows(path, pin, 1)
    path.write_text('{"query":"x","query":"z"}\n')
    with pytest.raises(ValueError):
        results.rows(path, file_hash(path), 1)
    path.write_text(json.dumps({"query": "a"}) + "\n")
    with pytest.raises(ValueError):
        results.rows(path, pin, 1)
    path.write_text('{"score":NaN}\n')
    with pytest.raises(ValueError):
        results.rows(path, file_hash(path), 1)
    link = tmp_path / "alias"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        results.rows(link, file_hash(path), 1)


def test_replay_word_priors_and_lexical_scores_without_answers():
    from types import SimpleNamespace

    from scripts import reasoning_styletalk_model as m

    def choice(words, text):
        return m.Choice(m.posterior(np.ones(11)), 0.1, -1.2)

    fake = SimpleNamespace(logits=lambda k, y: np.ones(11), candidate=choice)
    item = {
        "key": "x",
        "group": "y",
        "history": "A: Happy",
        "current": "B: Sure",
        "options": sorted(["r1", "r2"], key=text_hash),
    }
    p = [k.tolist() for k in m.posterior(np.ones(11))]
    row = {
        "prior": p,
        "replies": [p, p],
        "scores": {"lexical_only": [0.1, 0.1], "reply_only": [-1.2, -1.2]},
    }
    results.replay_words(fake, [item], [row])
    for name in ("lexical_only", "reply_only"):
        vals = row["scores"][name]
        vals[1] += 0.02
        with pytest.raises(ValueError):
            results.replay_words(fake, [item], [row])
        vals[1] -= 0.02
    row["prior"] = [[0.2, 0.3, 0.1, 0.2, 0.2], p[1], p[2]]
    with pytest.raises(ValueError):
        results.replay_words(fake, [item], [row])


def test_committed_attempt_cannot_be_rebound():
    import copy

    result = {
        "pin": results.CAPTURE,
        "freeze": "f",
        "predictions": "p",
        "completed": "t",
        "status_epoch": 123,
        "other": 3,
    }
    guard = {"result": "r", "freeze": "f"}
    summary = {"other": 3, "predictions": "p"}
    report = {
        "result": result,
        "guard": guard,
        "graded": False,
        "phase": "capture",
        "predictions": "p",
    }
    results.check_archive(report, guard, result, summary, "r")
    for key, value in (
        ("result", {}),
        ("guard", {}),
        ("graded", 1),
        ("phase", "checks"),
        ("predictions", "q"),
    ):
        with pytest.raises(ValueError):
            results.check_archive(report | {key: value}, guard, result, summary, "r")
    for key, value in (("freeze", "k"), ("pin", "q"), ("other", 9)):
        changed = copy.deepcopy(report)
        changed["result"][key] = value
        with pytest.raises(ValueError):
            results.check_archive(changed, guard, changed["result"], summary, "r")
    with pytest.raises(ValueError):
        results.check_archive(report, guard, result, summary, "changed")
