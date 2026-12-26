from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest


@pytest.fixture
def feedback(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_feedback
    return v6_feedback


def test_dialogue_labels_do_not_require_follow_up_annotation(tmp_path, feedback):
    entry = {"meeting": "M", "team": "T", "split": "train", "speakers": {"A": "speaker"}, "has_disfluency": False}
    path = tmp_path / "acts.zip"
    with ZipFile(path, "w") as z:
        z.writestr("words/M.A.words.xml", '<s xmlns:n="http://nite.sourceforge.net/"><w n:id="word1" '
                   'starttime="1.31" endtime="1.68">Yeah</w></s>')
        z.writestr("dialogueActs/M.A.dialog-act.xml",
                   '<s xmlns:n="http://nite.sourceforge.net/"><dact n:id="id1"><n:pointer role="da-aspect" '
                   'href="da-types.xml#id(ami_da_1)"/><n:child href="a#id(word1)"/></dact></s>')
    with ZipFile(path) as z:
        assert not feedback.parse_meeting_annotations(z, entry)[0]
        results = feedback.parse_meeting_annotations(z, entry, all_acts=True)[0]
        assert len(results) == 1 and results[0]["da_type"] == "ami_da_1"
        assert results[0]["norm_text"] == "yeah"


def test_word_frames_use_only_complete_ticks_inside_the_word(feedback):
    frames = np.arange(4 * 40).reshape(-1, 1)
    sliced = feedback.bounds(1.31, 1.689)
    assert sliced == (17, 21)
    a, b = sliced
    assert np.array_equal(frames[4 * a:4 * b], frames[68:84])
    assert feedback.bounds(0.01, 0.13) is None
    assert feedback.bounds(0.08, 0.24) == (1, 3)


def test_same_person_word_pairs_are_disjoint_and_ignore_the_prediction(feedback):
    rows = []
    for i, (person, word, label, dt) in enumerate([
        ("x", "yes", 1, 0.53), ("x", "yes", 0, 0.49), ("x", "yes", 0, 0.51),
        ("y", "yes", 1, 0.49), ("y", "ok", 0, 0.52), ("x", "ok", 1, 0.54),
        ("x", "ok", 0, 1.31), ("z", "yes", 1, 0.33), ("z", "yes", 0, 0.37),
    ]):
        rows.append({"person": person, "team": "team", "word": word, "target": label, "seconds": dt, "clip": i})
    pairs = feedback.match(rows, True)
    assert set(pairs) == {(0, 2), (7, 8)}
    assert set(feedback.match(rows, False)) == {(0, 2), (7, 8), (5, 6)}
    estimates = feedback.success(np.array([[0.8, 1, 0.8, 1, 1, 1, 1, 0.4, 0.1]]), pairs)
    np.testing.assert_allclose(estimates, [[0.5, 1]])


def test_pair_intervals_resample_teams_and_not_words(feedback):
    rows = [{"team": str(i // 4), "word": "mhm", "person": str(i // 2)} for i in range(8)]
    neutral = [0.5] * 8
    estimates = feedback.relative(rows, [(0, 1), (2, 3), (4, 5), (6, 7)], ["duration", "acoustics", "v5", "x"],
                                  np.array([neutral, neutral, neutral, [1, 0, 1, 0, 0, 1, 0, 1]]))
    assert estimates["teams"] == 2 and estimates["pairs"] == 4
    assert estimates["models"]["x"]["accuracy"] == 0.5
    assert estimates["models"]["x"]["ci95"] == [0, 1]
    assert estimates["models"]["x"]["v5_delta_ci95"] == [-0.5, 0.5]


def test_icsi_transfer_uses_only_human_single_word_acts(monkeypatch, tmp_path, feedback):
    from v6_feedback_icsi import meeting_items

    path = tmp_path / "nxt.zip"
    with ZipFile(path, "w") as z:
        words = []
        acts = []
        for i, (text, code) in enumerate([("yeah", "b"), ("Yes", "s^aa"), ("okay", "s^aa"), ("yeah", "s^am"),
                                          ("right", "s^bk"), ("no!", "b"), ("weekend", "s^aa")]):
            words.append(f'<w n:id="i{i}" c="W" starttime="{i}" endtime="{i + 0.45}">{text}</w>')
            acts.append(f'<dialogueact n:id="a{i}" type="{code}" participant="p"><n:child href="f#id(i{i})"/></dialogueact>')
        for folder, ext, rows in [("Words", "words", words), ("DialogueActs", "dialogue-acts", acts)]:
            z.writestr(f"ICSIplus/{folder}/A.B.{ext}.xml",
                       '<s xmlns:n="http://nite.sourceforge.net/">' + "".join(rows) + "</s>")
    with ZipFile(path) as z:
        rows = list(meeting_items(z, "A", [(1.95, 2.15, "word", "someone", "hmm"), (5, 5.46, "word", "p", "no!")]))
    assert [(r[0]["word"], r[0]["target"]) for r in rows] == [("yeah", 1), ("yes", 0), ("no", 1)]
    assert all(r[0]["team"] == "A" and r[0]["person"] == "p" for r in rows)
