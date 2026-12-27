import itertools
from copy import deepcopy
from unittest import TestCase

from scripts import v6_reply_corpus as corpus


def record(actor="1001", phrase="IEO", delivery="neutral", take="XX"):
    code = {"happy": "HAP", "angry": "ANG", "neutral": "NEU"}[delivery]
    return {
        "pair_id": actor + phrase,
        "example_id": actor + phrase + delivery,
        "history": [{"role": "assistant", "text": "What happened?"}],
        "audio_path": f"data/delivery/audio/{actor}_{phrase}_{code}_{take}.wav",
        "script_text": "Here",
        "system_prompt": "Listen.",
        "split": "train",
        "delivery": delivery,
        "script_id": "cremad_" + phrase,
        "speaker": "cremad_" + actor,
        "recording_setup": "cremad_studio",
        "needs_audio": True,
        "evidence": "good",
        "target_reply": "A " + delivery + " reply.",
        "allowed_action": "answer",
    }


def pair():
    return [record(), record(delivery="happy")]


class CorpusTest(TestCase):
    def test_only_public_pairs_survive(self):
        import json

        rows = pair() + [{"pair_id": None, "audio_path": "outside.wav"}]
        self.assertEqual(corpus.public_rows(map(json.dumps, rows)), pair())

    def test_refuses_unregistered_audio(self):
        for key, bad in (
            ("speaker", "cremad_1003"),
            ("audio_path", "../1001_IEO_NEU_XX.wav"),
            ("audio_path", "data/delivery/audio/1001_IEO_HAP_XX.wav"),
            ("recording_setup", "home"),
            ("needs_audio", False),
            ("split", "dev"),
            ("delivery", "surprised"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                corpus.validate_source(record() | {key: bad})

    def test_comparison_requires_identical_language_and_context(self):
        for key, bad in (
            ("script_text", "Away"),
            ("history", []),
            ("system_prompt", "Listen carefully."),
            ("target_reply", record()["target_reply"]),
            ("speaker", "cremad_1002"),
        ):
            rows = pair()
            rows[1][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                corpus.form_panel(rows)

    def test_one_utterance_per_file_many_comparisons(self):
        neutral, _happy = pair()
        rows = pair() + [
            neutral | {"pair_id": "second", "example_id": "other"},
            record(delivery="angry") | {"pair_id": "second"},
        ]
        first = corpus.form_panel(rows)
        self.assertEqual(first, corpus.form_panel(rows[::-1]))
        self.assertEqual(len(first["clips"]), 3)
        self.assertEqual(len(first["pairs"]), 2)
        self.assertEqual(len(first["expressive_pairs"]), 1)
        self.assertEqual(
            sorted(tuple(sorted(p)) for p in first["pairs"] + first["expressive_pairs"]),
            list(itertools.combinations(range(3), 2)),
        )
        changed = deepcopy(rows)
        changed[2]["target_reply"] = "Something else."
        with self.assertRaises(ValueError):
            corpus.form_panel(changed)

    def test_actor_script_or_reply_reuse_rejected(self):
        base = corpus.form_panel(pair())
        for k in ("speaker", "script_id", "target_reply", "audio_path"):
            clips = [
                {j: "other" + str(value) for j, value in x.items()} | {k: x[k]}
                for x in base["clips"]
            ]
            with self.subTest(key=k), self.assertRaises(ValueError):
                corpus.assert_disjoint([base, {"clips": clips}])

    def test_duplicate_unnatural_control_rejected(self):
        for rows in (
            pair()[:1],
            pair() * 2,
            [record(), record()],
            [record(delivery="angry"), record(delivery="happy")],
        ):
            with self.assertRaises(ValueError):
                corpus.form_panel(rows)
