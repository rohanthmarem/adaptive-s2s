from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))


def test_meeting_splits_reject_shared_participants():
    from prepare_conversation import meeting_split
    from prepare_sbc import split
    from score_conversation import partitions

    assert meeting_split("EN2006a") == meeting_split("EN2006b") == "test"
    assert meeting_split("EN2001d") == "validation"
    assert split(44) == split(59) == "test"
    rows = [
        {"meeting": "x", "split": "train", "speakers": {"A": "a"}, "samples": 16000},
        {"meeting": "y", "split": "test", "speakers": ["a", "b"], "samples": 16000},
    ]
    with pytest.raises(ValueError, match="overlap"):
        partitions(rows)
    rows[1]["speakers"] = ["c", "b"]
    assert partitions(rows)["test"]["speakers"] == 2


def test_annotations_keep_real_intervals_but_mask_uncertain_laughter():
    from prepare_conversation import labels

    items = [
        (0.8, 0.8, "laugh", "s1", ""),
        (0.56, 0.8, "laugh", "s2", ""),
        (0.8, 0.9, "filler", "s1", "um"),
        (0.4, 0.8, "word", "s1", "a"),
    ]
    y = labels(items, 20)
    assert y.shape == (20, 2)
    assert (y[7:10, 0] == 1).all()
    assert y[10].tolist() == [-1, 1]
    assert (y[11:16, 0] == -1).all()
    assert (y[16:, :] == 0).all()


def test_mask_and_padding_do_not_enter_frame_metrics(tmp_path):
    from train_conversation import dataset, report

    entries = []
    for name, n in (("a", 65), ("b", 18)):
        y = np.zeros((n, 2), dtype=np.int8)
        y[1:5, :] = 1
        y[5:12, 0] = -1
        entries.append({"meeting": name, "ticks": n, "split": "test"})
        np.savez(tmp_path / f"{name}.npz", labels=y, x=np.ones((n, 4, 37), np.float32))
    data = dataset(tmp_path, entries, "test")
    x, y, spans = data
    assert x.shape == (3, 64, 4, 37)
    assert spans == {"a": slice(0, 65), "b": slice(128, 146)}
    assert torch.all(y[1, 1:] == -1)
    p = (y.reshape(-1, 2).numpy() != 0).astype(float)
    result = report(data, p, [0.8, 0.8])
    for outcome in result.values():
        assert outcome["ap"] == 1.0 and outcome["f1"] == 1.0
        assert outcome["hits"] == outcome["actual"] == outcome["predictions"] == 2
        assert outcome["false_alarms_per_10m"] == 0


def test_event_matching_is_one_to_one_at_the_inclusive_iou_boundary():
    from score_transcript import combine, counts, matching
    from train_conversation import intersecting_events

    truth = [(100.08, 100.4), (102.4, 102.8)]
    events = [(100.32, 100.4), (102.45, 102.65), (102.65, 102.8)]
    assert matching(truth, events, "iou") == {0, 1}
    assert matching(truth, events, "midpoint") == {0, 1}
    assert intersecting_events([(0, 4)], [(3, 4)]) == {0}
    assert intersecting_events([(0, 4)], [(3.01, 4)]) == set()
    assert intersecting_events([(0, 3), (4, 7)], [(0, 7)]) == {0}
    assert intersecting_events([(0, 3)], [(0, 0)]) == set()
    assert combine(events[:1], truth) == truth
    assert counts(truth, events[:1], truth, "iou")["only_ids"] == 1
    with pytest.raises(ValueError):
        matching([], [], "bogus")


def test_clips_hide_labels_and_exclude_short_ambiguous_and_mixed_examples():
    from bridge_delivery import CLIP, select

    y = np.zeros((7 * CLIP, 2), np.int8).reshape(7, CLIP, 2)
    y[0, :3, 0] = 1
    y[1, :3, 1] = 1
    y[3, :2, 0] = 1
    y[4, :3, :] = 1
    y[5, :2, 0] = -1
    words = [(i * 1.28, i * 1.28 + 0.4, "word", "p", "today") for i in range(6)]
    words.extend([(0, 0.24, "laugh", "p", "laugh"), (1.28, 1.67, "filler", "p", "um")])
    clips = select(y.reshape(-1, 2), words, np.random.default_rng(4))
    assert clips == [(0, 0, "today"), (1, 1, "today"), (2, 2, "today")]


def test_swapping_stays_within_recording_and_preserves_the_prompt_words():
    from bridge_delivery import shifted_indices
    from ground_delivery import pair
    from token_compatibility import subset

    rows = [
        {"meeting": name, "label": i, "words": f"phrase {i}"} for name in ("m1", "m2") for i in range(3)
    ]
    shifted = shifted_indices(rows)
    assert sorted(shifted) == list(range(len(rows)))
    assert all(i != j and rows[i]["meeting"] == rows[j]["meeting"] for i, j in enumerate(shifted))
    inputs = pair(rows)
    assert len(inputs) == 4
    for items, label, slot in inputs:
        assert items[0]["meeting"] == items[1]["meeting"]
        assert items[slot]["label"] == label != 2
        assert items[1 - slot]["label"] == 2
    assert sorted(x["label"] for x in subset(rows, 1, 1)) == [0, 1, 2]


def test_sbc_cues_are_removed_from_the_words_control():
    from prepare_sbc import markers, units

    clean, target = markers("(H) @ye=ah, uh -- ?")
    assert clean == "yeah" and target == [1, 1, 1, 1, 1, 1]
    lines = "0.0 1.0 A: (H) he=llo?\n1.0 1.9 [hello]\n2 2.01 word\n3 4 hello.\n5 6 B: hello."
    parsed = list(units(lines))
    assert len(parsed) == 3 and len({r["text"] for r in parsed}) == 1
    assert parsed[0]["speaker"] == parsed[1]["speaker"] != parsed[2]["speaker"]


def test_compare_identical_words_only_within_speaker_and_recording():
    from train_sbc import CUES, matched

    rows = [
        {"recording": n, "speaker": p, "text": w}
        for n, p, w in [
            ("a", 1, "yes"),
            ("a", 1, "yes"),
            ("b", 1, "yes"),
            ("a", 2, "yes"),
            ("a", 1, "no"),
            ("a", None, "yes"),
            ("a", None, "yes"),
        ]
    ]
    target = np.zeros((len(rows), len(CUES)))
    target[[0, 2, 3, 4, 5]] = 1
    result = matched(rows, target, target)
    assert all(v["pairs"] == v["correct"] == 1 for v in result.values())
    assert all(v["accuracy"] == 0.5 for v in matched(rows, target, np.zeros_like(target)).values())


def test_anti_collapse_penalty_is_masked_and_prefers_diverse_codes():
    from train_sbc import diversity

    flat = torch.zeros((1, 4, 6))
    z = flat.clone()
    z[0, 0, :] = 0.4
    z[0, 1, :] = -0.4
    mask = torch.tensor([[True, True, False, False]])
    assert diversity(z, mask) < diversity(flat, mask)
    z[0, 2:, :] = 99
    assert diversity(z, mask).item() == 0


def test_voice_note_speaker_shuffle_and_paired_interval():
    from voice_note_fusion import paired_interval, shuffled

    users = np.array(["a", "a", "a", "b", "b", "b"])
    order = shuffled(users, 7)
    assert all(users == users[order])
    assert not (order == np.arange(len(users))).any()
    y = np.array([0, 1, 2, 0, 1, 2])
    assert paired_interval(y, y, y, users) == [0, 0]
    assert paired_interval(y, (y + 1) % 3, y, users) == [1, 1]


def test_agent_calibration_rejects_non_feasible_false_alarm_budget():
    from calibrate_cues import choose

    target = np.zeros(100)
    target[2:6] = 1
    examples = {"a": (target, [(0.16, 0.48, 0.98), (3.0, 3.5, 0.93)])}
    selected, _ = choose(examples)
    assert 0.93 < selected["cut"] <= 0.98 and selected["precision"] == 1
    with pytest.raises(ValueError, match="No validation"):
        choose({"a": (target, [(1, 2, 0.99)])})


def test_appeal_pairs_need_identical_words_people_recording_and_no_other_markers():
    from train_intonation import paired_indices, paired_scores

    def row(word="okay", speaker=2, meeting="X", target=0, other=0):
        return {
            "recording": meeting,
            "speaker": speaker,
            "text": word,
            "labels": [other, 0, 0, 0, 0, target],
        }

    rows = [
        row(),
        row(target=1),
        row(),
        row("ok", target=1),
        row(speaker=3, target=1),
        row(meeting="Y", target=1),
        row(target=1, other=1),
        row(""),
        row("", target=1),
        row(speaker=None),
        row(speaker=None, target=1),
    ]
    assert paired_indices(rows) == [1, 0]
    data = paired_scores(torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0]))
    assert data["ranking"] == 0.5
    assert data["both"] == pytest.approx(1 / 3)
    assert data["absolute"] == 0.5


@pytest.mark.parametrize("representation", ["digits", "lookup"])
def test_phrase_prefix_learns_from_real_ids_and_ignores_padding(representation):
    from train_intonation import PhrasePrefix

    torch.manual_seed(1)
    prefix = PhrasePrefix(40, representation).eval()
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 90, 91, 92]])
    mask = torch.tensor([[True, True, True, False, False, False]]).repeat(2, 1)
    result = prefix(ids, mask)
    assert result.shape == (2, 40)
    torch.testing.assert_close(result[0], result[1])
    result.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in prefix.parameters())
    if representation == "lookup":
        grad = prefix.table.weight.grad
        assert grad[0].abs().sum() > 0 and grad[3:].count_nonzero() == 0


def test_pitch_rule_increases_when_final_frequency_rises_and_handles_missing_pitch():
    from score_intonation import prosody

    ascending = prosody(np.array([90, 100, 110, 120, 140, 160, 0], dtype=float), 0.35)
    descending = prosody(np.array([160, 140, 120, 110, 100, 90, 0], dtype=float), 0.35)
    assert ascending[0] > 0 > descending[0]
    assert np.isfinite(prosody(np.zeros(20), 0.45)).all()
    assert prosody(np.zeros(20), 0.45)[0] == 0


def test_training_question_variants_exclude_held_out_forms_and_align_reversed_answers():
    from train_intonation import NOVEL, PROMPTS, TRAIN_FORMS, query

    assert set(TRAIN_FORMS) & (set(PROMPTS) - {"train"}) == set()
    assert set(NOVEL).isdisjoint(TRAIN_FORMS)
    assert len({query(name)[0] for name in set(TRAIN_FORMS) | set(PROMPTS)}) == len(
        set(TRAIN_FORMS) | set(PROMPTS)
    )
    assert query("train")[1:] == (" no", " yes")
    assert query("inverse")[1:] == (" yes", " no")
    assert query("mark")[1:] == PROMPTS["punctuation"][1:]


def test_known_cue_uses_existing_token_and_keeps_unknown_for_words_only():
    from train_intonation import prompt_tokens

    class Vocabulary:
        def encode(self, text, add_special_tokens):
            return [{" unknown": 1, " question": 2, " statement": 3}[text]]

    tok = Vocabulary()
    words = [[99, 98], [97]]
    idx = torch.tensor([1, 0])
    assert prompt_tokens(tok, words, [5, 6], idx, None) == [[99, 98, 1, 5, 6], [97, 1, 5, 6]]
    assert prompt_tokens(tok, words, [5, 6], idx, [" question", " statement"]) == [
        [99, 98, 3, 5, 6],
        [97, 2, 5, 6],
    ]
    assert words == [[99, 98], [97]]


def test_chat_prompt_preserves_choices_without_disclosing_label_order():
    from score_intonation import chat_prompt

    same = {"text": "okay"}
    positive = chat_prompt({**same, "labels": [0, 0, 0, 0, 0, 1]}, "unknown", "inverse")
    negative = chat_prompt({**same, "labels": [0, 0, 0, 0, 0, 0]}, "unknown", "inverse")
    assert positive == negative and "okay" in positive
    assert "yes or no" in positive.lower()
    for task in ("train", "contour", "paraphrase"):
        assert "yes or no" in chat_prompt(same, "question", task).lower()
    assert ". or ?" in chat_prompt(same, "statement", "mark")


def test_illustrative_audio_has_a_common_gain_and_rejects_clipping():
    from conversation_examples import clip_for_listening

    raw = np.linspace(-0.01, 0.01, 400)
    boosted = clip_for_listening(raw)
    assert len(boosted) == len(raw)
    assert boosted[0] == boosted[-1] == 0
    np.testing.assert_allclose(boosted[32:-32], raw[32:-32] * 10**1.5)
    with pytest.raises(ValueError, match="clip"):
        clip_for_listening(raw * 100)


def test_word_audit_uses_shared_time_coverage_and_counts_matches_once():
    from score_notes import compare_words, summarize_words

    truth = [
        (1.0, 1.3, "word", "a", "Don't"),
        (1.3, 1.55, "filler", "a", "um"),
        (1.55, 1.88, "word", "a", "stop"),
        (1.9, 2.1, "word", "b", "now"),
        (2.1, 2.4, "word", "a", "okay"),
    ]
    hypothesis = [
        {"text": s, "start": a, "end": b}
        for s, a, b in [
            ("outside", 0.1, 0.2),
            ("dont", 1.0, 1.3),
            ("uh", 1.3, 1.55),
            ("go", 1.55, 1.88),
            ("Now.", 1.9, 2.1),
            ("again", 2.12, 2.14),
            ("okay?", 2.15, 2.4),
        ]
    ]
    result = compare_words(truth, hypothesis)
    assert result["reference"] == 4 and result["edits"] == 2
    assert len(result["offsets"]) == 3
    rates = summarize_words([result, result])
    assert rates["edits"] == 4 and rates["rate"] == 0.5 and rates["within_200ms"] == 1.0
