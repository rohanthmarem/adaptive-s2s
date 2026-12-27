import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from inkling_duplex.clarification import REPEAT_REQUEST, CallInkling
from inkling_duplex.context_window import WindowedInkling
from inkling_duplex.engine import Settings, generate_reply
from inkling_duplex.llm import RANKING_GUIDANCE, VOICE_PERSONA, Turn


class SpokenRepair(unittest.TestCase):
    def utterance(self, policy, utterance, history=(), *, quoted=True):
        cue = json.dumps(utterance) + " terminal=fall urgency=high evidence=good" if quoted else ""
        turns = [*history, Turn("user", utterance, cue)]
        words, previews = [], []
        settings = Settings(
            reply_policy=policy, system=VOICE_PERSONA + RANKING_GUIDANCE, join_unspoken=True
        )
        with patch.object(
            WindowedInkling, "stream", return_value=iter(["Model", " speech."])
        ) as source:
            decoder = CallInkling.__new__(CallInkling)
            report = generate_reply(
                decoder,
                settings,
                turns,
                lambda text, at: words.append(text),
                on_preview=previews.append,
            )
        return source, " ".join(words), previews, report

    def test_uncertain_spelling_never_reaches_generation_preview_or_playback(self):
        for policy in ("separate", "guarded"):
            for utterance in (
                "Can you explain how to make a hange?",
                "Tell me how to do the HANGE please.",
                "How do we prepare a hang?",
                "What is a hānge?",
                "Can you show me a hang?",
            ):
                with self.subTest(policy=policy, utterance=utterance):
                    source, heard, previews, stats = self.utterance(policy, utterance)
                    source.assert_not_called()
                    self.assertEqual(heard, REPEAT_REQUEST)
                    self.assertTrue(all(p in REPEAT_REQUEST for p in previews))
                    self.assertEqual(stats.tokens, 0)

    def test_unquoted_and_interrupted_user_fragments(self):
        history = [Turn("user", "Please teach me how to do"), Turn("assistant", "")]
        for policy in ("separate", "guarded"):
            for quoted in (False, True):
                with self.subTest(policy=policy, quoted=quoted):
                    source, heard, _, _ = self.utterance(policy, "a hang?", history, quoted=quoted)
                    source.assert_not_called()
                    self.assertEqual(heard, REPEAT_REQUEST)

    def test_does_not_repeat_a_repair_after_an_unambiguous_new_turn(self):
        history = [Turn("user", "Explain a hange."), Turn("assistant", REPEAT_REQUEST)]
        for policy in ("guarded", "separate"):
            for utterance in (
                "How do you cook a hāngī?",
                "How do you hang a picture?",
                "How do I get the hang of it?",
                "How is the name Hange pronounced?",
                "Can you hang on for a moment?",
                "Will they hang out today?",
                "How do I fix a computer hang?",
                "What is the capital of Peru?",
            ):
                with self.subTest(policy=policy, utterance=utterance):
                    source, heard, _, _ = self.utterance(policy, utterance, history)
                    source.assert_called_once()
                    self.assertEqual(heard, "Model speech.")

    def test_saved_recognition_inputs_with_model_replaced_by_a_sentinel(self):
        path = Path("out/policy/confidence/capture.jsonl")
        if not path.is_file():
            self.skipTest("Local ASR capture unavailable")
        capture = path.read_bytes()
        receipt = json.loads(Path("experiments/policy/confidence/capture.json").read_bytes())
        self.assertEqual(hashlib.sha256(capture).hexdigest(), receipt["sha256"])
        rows = [json.loads(line) for line in capture.splitlines()]
        self.assertEqual(len(rows), 174)
        for policy in ("guarded", "separate"):
            recognized = repaired = 0
            for row in rows:
                if row["status"] != "ok":
                    continue
                recognized += 1
                source, heard, previews, _ = self.utterance(policy, row["transcript"])
                if heard == REPEAT_REQUEST:
                    self.assertEqual(source.call_count, 0)
                    self.assertTrue(all(piece in REPEAT_REQUEST for piece in previews))
                    repaired += 1
                if "hange" in row["transcript"].lower().strip("?.!").split():
                    self.assertTrue(heard == REPEAT_REQUEST)
            self.assertEqual((recognized, repaired), (166, 1))
