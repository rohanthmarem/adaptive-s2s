import copy
import hashlib
import math

import numpy as np
import pytest


def file(lang, index, source="original", prefix=2):
    name = f"{prefix:04}_{index:04}_turn_01.wav"
    if source == "task1":
        name = f"task1_{lang}_" + name
    return f"no_concat/{lang}/task4/{name}"


def tree(lang):
    return [
        {
            "type": "file",
            "path": file(lang, i, "task1" if i >= 50 else "original", 1 + i % 8),
            "size": 4000,
            "lfs": {"size": 4000, "oid": hashlib.sha256(str(i).encode()).hexdigest()},
        }
        for i in range(100)
    ]


def test_sorted_inventory_cannot_escape_or_change_the_pinned_manifest():
    from scripts import v6_humdial_data as d

    rows = tree("en")
    spec = sorted((r["path"], r["size"], r["lfs"]["oid"]) for r in rows)
    sha = hashlib.sha256("".join(f"{p}\t{n}\t{h}\n" for p, n, h in spec).encode()).hexdigest()
    assert d.trees("en", rows[::-1], sha) == spec
    for change in ("path", "size", "oid", "version", "repeat", "language", "missing"):
        faulty = copy.deepcopy(rows)
        if change == "path":
            faulty[0]["path"] = "../../file"
        elif change == "size":
            faulty[0]["size"] += 5
        elif change == "oid":
            faulty[0]["lfs"]["oid"] = "a" * 63
        elif change == "version":
            faulty[0]["lfs"]["oid"] = "e" * 64
        elif change == "repeat":
            faulty[0] = faulty[1]
        elif change == "language":
            faulty[0]["path"] = file("zh", 0)
        else:
            faulty.pop()
        with pytest.raises(ValueError):
            d.trees("en", faulty, sha)


def test_source_groups_are_not_assumed_to_be_talkers():
    from scripts import v6_humdial_data as d

    assert d.groups(file("zh", 9, "task1", 201)) == ("zh", "task1", "task1_zh_0201")
    assert d.groups(file("en", 12)) == ("en", "original", "0002")
    with pytest.raises(ValueError):
        d.groups("no_concat/en/task4/task1_zh_0201_0009_turn_01.wav")
    with pytest.raises(ValueError):
        d.groups("no_concat/en/task4/0001_0037_turn_01.wav/../../file")


def test_mono_wave_subtick_must_not_be_silently_dropped():
    import io

    import soundfile as sf

    from scripts import v6_humdial_data as d

    for shape in [(1248,), (3000, 2), (3170,)]:
        raw = io.BytesIO()
        sf.write(raw, np.linspace(-0.2, 0.31, math.prod(shape)).reshape(shape), 16000, format="WAV")
        if shape == (3170,):
            y = d.waveform(raw.getvalue())
            assert y.dtype == np.float32 and y.shape == (3170,)
        else:
            with pytest.raises(ValueError):
                d.waveform(raw.getvalue())


def test_inference_seal_has_no_annotations_or_content():
    from scripts import v6_humdial_predict as p

    names = ["a", "b"]
    preds = {k: np.ones((2, 200, 7), np.float32) for k in names}
    p.verify(preds, names)
    for bad in (
        preds | {"label": np.ones(200)},
        {"a": preds["a"]},
        {"a": preds["a"], "b": np.ones((2, 200, 8))},
    ):
        with pytest.raises(ValueError):
            p.verify(bad, names)
    preds["a"][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        p.verify(preds, names)


def test_frozen_listener_head_merges_calm_and_neutral_once():
    from scripts import v6_humdial_predict as p

    logit = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.5]])
    scores = p.collapse({"actor": logit, "listener": logit - 1})
    assert scores.shape == (2, 1, 7)
    assert scores[0, 0, 4] == pytest.approx(1 + math.log(2))
    assert scores[1, 0, 4] == pytest.approx(math.log(2))
    assert scores[0, 0, 6] == pytest.approx(1.5)


def question(lang="en"):
    from scripts import v6_humdial_data as d

    names = d.PLAN["labels"][lang]
    return {
        "dialogue_id": "clip_15",
        "turns": [
            {
                "turn_id": 1,
                "split_audio_file": "task4/0002_0015_turn_01.wav",
                "text": "Words",
                "text_emotion": names[3],
                "emotion": names[1],
                "answer": "C",
                "prompt_text": "Choose\n"
                + "\n".join(f"{c}. {names[i]}" for c, i in zip("ABCD", (3, 2, 1, 0))),
            }
        ],
    }


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_join_checks_option_order_and_asserts_answer_matches_emotion(lang):
    from scripts import v6_humdial_score as s

    row = question(lang)
    decoded = s.annotation(lang, row)
    assert decoded["options"] == [3, 2, 1, 0] and decoded["gold"] == 1 and decoded["conflict"]
    turn = row["turns"][0]
    turn["answer"] = "A"
    with pytest.raises(ValueError):
        s.annotation(lang, row)
    turn["answer"] = "C"
    turn["prompt_text"] = turn["prompt_text"].replace("D.", "A.")
    with pytest.raises(ValueError):
        s.annotation(lang, row)


def test_choice_likelihood_and_unrestricted_scores_are_independent():
    from scripts import v6_humdial_score as s

    cases = [s.annotation("en", question())]
    x = np.array([[1.0, 5.0, 3.0, 0.0, -1.0, 6.0, -3.0]])
    m = s.rates(x, cases)
    assert m["four"][0] and not m["seven"][0]
    assert m["ce4"][0] == pytest.approx(np.log(np.exp(x[0, :4]).sum()) - 5)
    assert m["ce7"][0] == pytest.approx(np.log(np.exp(x[0]).sum()) - 5)
    assert not s.rates(np.zeros_like(x), cases)["four"][0]


def test_matched_seed_average_and_file_cluster_bootstrap():
    from scripts import v6_humdial_score as s

    rows = [
        {"language": l, "source": k, "prefix": k + str(i % 4)}
        for l in ("en", "zh")
        for k in ("task1", "original")
        for i in range(50)
    ]
    delta = np.ones((3, 200))
    delta[0, :] = -1
    effect = s.paired(delta, rows, draws=500)
    assert effect["mean"] == pytest.approx(1 / 3)
    assert effect["interval"] == pytest.approx([1 / 3, 1 / 3])
    assert effect["seed_effects"] == [-1, 1, 1]
    assert effect["minimum_leave_prefix_out"] == pytest.approx(1 / 3)
    delta[:, 1::4] = -1
    a = s.paired(delta, rows, draws=500)
    assert a == s.paired(delta, rows, draws=500)
    assert np.ptp(a["interval"]) > np.ptp(a["item_interval"])
    with pytest.raises(ValueError):
        s.paired(delta[:, :-1], rows)


def test_bilingual_choice_audit_counts_text_distractors_and_uses_all_rows():
    from scripts import v6_humdial_score as s

    cases = [s.annotation(l, question(l)) for l in ("en", "zh")]
    cases[0]["gold"] = 2
    cases[0]["position"] = 1
    cases[1]["conflict"] = False
    cases[1]["distractor"] = cases[1]["gold"]
    result = s.audit(cases)
    assert result["n"] == 2
    assert result["text_distractor_offered"] == 1
    assert result["targets"] == [0, 1, 1, 0, 0, 0, 0]
    assert result["positions"] == [0, 1, 1, 0]
    assert result["majority_position"] == 0.5
    assert result["majority_available_label"] == 0.5
    assert result["resubstitution_option_set_ceiling"] == 0.5
    rates = s.metrics(np.ones((3, 2, 7)), cases)
    summary = s.summarize(rates, cases, [0, 1])
    assert summary["n"] == 2
    assert summary["ce4"] == pytest.approx(math.log(4))
    assert summary["text_error4"] == 0.5
    assert summary["macro_recall"] == {"four": 0, "seven": 0}


def test_coupled_permutations_preserve_language_source_and_shuffle_full_logits():
    from scripts import v6_humdial_score as s

    rows = []
    for lang in ("en", "zh"):
        for source in ("task1", "original"):
            for i in range(7):
                item = s.annotation(lang, question(lang))
                item.update(
                    source=source,
                    gold=i,
                    options=[i, (i + 1) % 7, (i + 2) % 7, (i + 3) % 7],
                    position=0,
                )
                rows.append(item)
    maps = s.permutations(rows, count=40)
    for indices in s.strata(rows).values():
        assert np.all(np.sort(maps[:, indices], axis=1) == indices)
    assert not np.all(maps == np.arange(len(rows)))
    logits = np.eye(7)[[r["gold"] for r in rows]]
    a = s.shuffled([logits], rows, maps)
    for key in ("four", "seven"):
        check = np.mean([s.rates(logits[indices], rows)[key].mean() for indices in maps])
        assert a[key]["mean"] == pytest.approx(check)


def test_joint_gate_rejects_ranking_only_or_damaged_language():
    from scripts import v6_humdial_score as s

    main = {
        "mean": 0.05,
        "interval": [0.02, 0.09],
        "seed_effects": [0.05] * 3,
        "minimum_leave_prefix_out": 0.03,
    }
    contrasts = {
        key: {"mixed.grown-mixed.matched": {"four": dict(main), "seven": {"mean": 0.0}}}
        for key in ("all", "en", "zh")
    }
    assert s.decision(contrasts)["pass"]
    for subset, target, metric, value in (
        ("all", "four", "mean", 0.04),
        ("all", "seven", "mean", -0.01),
        ("zh", "four", "mean", -0.11),
        ("all", "four", "interval", [0.0, 0.1]),
        ("all", "four", "seed_effects", [0.1, -0.02, 0.07]),
        ("all", "four", "minimum_leave_prefix_out", -0.002),
    ):
        mutated = copy.deepcopy(contrasts)
        mutated[subset]["mixed.grown-mixed.matched"][target][metric] = value
        assert not s.decision(mutated)["pass"]


@pytest.mark.parametrize("lang,label", [("zh", "厌恶"), ("en", "disgust")])
def test_released_answer_includes_both_position_and_text(lang, label):
    from scripts import v6_humdial_score as s

    row = question(lang)
    turn = row["turns"][0]
    turn["answer"] = "C. " + label
    turn["emotion"] = "disgust"
    assert s.annotation(lang, row)["position"] == 2
    for bad in ["B. " + label, "C. neutral", "C. " + label + " extra"]:
        turn["answer"] = bad
        with pytest.raises(ValueError):
            s.annotation(lang, row)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_duplicate_options_preserve_position_loss_and_reveal_the_shortcut(lang):
    from scripts import v6_humdial_data as d
    from scripts import v6_humdial_score as s

    row = question(lang)
    words = d.PLAN["labels"][lang]
    turn = row["turns"][0]
    turn.update(
        emotion=words[2],
        text_emotion=words[2],
        answer="B. " + words[2],
        prompt_text="Choose\n"
        + "\n".join(k + ". " + words[j] for k, j in zip("ABCD", (4, 2, 3, 2))),
    )
    item = s.annotation(lang, row)
    assert item["gold"] == 2 and not item["conflict"]
    assert s.shortcut(item["options"]) == 1
    assert s.shortcut([2, 3, 0, 5]) == 0
    assert s.shortcut([0, 4, 5, 4]) == 1
    stats = s.audit([item])
    assert stats["repeated_gold"] == stats["repeated"] == stats["first_duplicate_or_A_correct"] == 1
    assert stats["uniform_distinct_non_neutral"] == 0.5
    guess = np.array([[0.0, 0.0, 2.0, 1.0, 3.0, 0.5, -0.2]])
    rates = s.rates(guess, [item])
    assert rates["four"][0] == 0
    assert rates["non_neutral"][0] == 1
    assert rates["ce4"][0] == pytest.approx(np.log(np.exp(guess[0, [4, 2, 3, 2]]).sum()) - 2)
    assert rates["ce_unique"][0] == pytest.approx(np.log(np.exp(guess[0, [4, 2, 3]]).sum()) - 2)
    turn.update(answer="D. " + words[2])
    item = s.annotation(lang, row)
    assert s.audit([item])["first_duplicate_or_A_correct"] == 0
    assert not s.rates(guess, [item])["non_neutral"][0]
