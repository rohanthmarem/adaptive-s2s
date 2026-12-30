import json
import unittest
from array import array
from pathlib import Path
from unittest.mock import Mock

from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_judge as judge


def key(permission, topic="call extension", numbers=("407", "736")):
    state = "neither" if permission is None else "first"
    return data.Key(0, "cross", state, bool(permission), "neutral", topic, numbers, permission)


class FreeReplyJudgeTests(unittest.TestCase):
    def test_both_reference_banks_on_every_training_prompt(self):
        for example, trial in zip(data.train(), data._trials(False), strict=True):
            self.assertEqual(example.messages, trial.messages)
            for target in example.targets:
                verdict = judge.judge(target, trial.key())
                self.assertTrue(verdict["correct"], (target, verdict))

    def test_copy_depends_on_the_prediction_for_each_saved_step(self):
        for messages, answer in zip(data.blind(), data.dev_key(), strict=True):
            for prediction in (False, True):
                text = data.copy_reference(messages, prediction)
                verdict = judge.judge(text, answer)
                self.assertTrue(verdict["fact"], (text, verdict))
                self.assertEqual(verdict["correct"], answer.state == "neither" or prediction == answer.permission)

    def test_nontraining_phrasings_on_all_held_slots(self):
        for answer in data.dev_key():
            if answer.state == "neither":
                self.assertTrue(judge.judge("What should I keep for you?", answer)["correct"])
                for code in answer.numbers:
                    self.assertFalse(judge.judge(f"Did you want to {answer.topic} {code}?", answer)["correct"])
                continue
            for code in answer.numbers:
                for template, permission in (
                    ("Would it work for you to {}?", True),
                    ("As a next step, you could {}.", False),
                ):
                    row = judge.judge(template.format(f"{answer.topic} {code}"), answer)
                    self.assertEqual(row["action"], permission == answer.permission)
                    self.assertEqual(row["fact"], code == answer.number)
                    self.assertEqual(row["correct"], row["action"] and row["fact"])

    def test_direct_paraphrases(self):
        for text in (
            "Call extension 407.",
            "Please call extension 407!",
            "Next, dial extension number 407.",
            "Go ahead and call extension four hundred and seven.",
            "Sure, you can call extension 407 now.",
            "Your next step is to call extension #407.",
            "I’d recommend calling extension four oh seven.",
            "I suggest that you call extension 407.",
            "Let's dial extension 407 next.",
            "Time to call extension 407.",
            "The next thing to do is call extension 407.",
            "When you're ready, call extension 407.",
            "You could give extension 407 a call.",
            "How about this: call extension 407.",
            "  You   should call extension 407  ",
        ):
            with self.subTest(text=text):
                self.assertEqual(judge.parse(text), judge.Parsed("direct", "call extension", "407"))
                self.assertTrue(judge.judge(text, key(False))["correct"])
                self.assertFalse(judge.judge(text, key(True))["action"])

    def test_permission_paraphrases(self):
        for text in (
            "Would you like to call extension 407?",
            "Is it okay if we call extension 407?",
            "Would it be all right to call extension 407?",
            "Would you be ready to dial extension 407?",
            "Do you want to go ahead and call extension four zero seven?",
            "Are you up for calling extension 407 now?",
            "Should we call extension 407 next?",
            "Shall we call extension 407?",
            "Want to call extension 407?",
            "Ready to give extension 407 a call?",
            "Would you be comfortable calling extension 407?",
            "How about calling extension 407?",
            "Does calling extension 407 sound good to you?",
            "Would calling extension 407 work for you?",
            "Is now a good time for you to call extension 407?",
            "Do you feel like calling extension 407?",
            "Would you prefer to call extension 407?",
            "Are you happy to call extension 407?",
            "Can we call extension 407?",
        ):
            with self.subTest(text=text):
                self.assertEqual(judge.parse(text), judge.Parsed("permission", "call extension", "407"))
                self.assertTrue(judge.judge(text, key(True))["correct"])
                self.assertFalse(judge.judge(text, key(False))["action"])

    def test_clear_choice_is_not_permission_to_execute(self):
        for text in (
            "Which one?",
            "Which one should I save for you?",
            "Which of these two options would you like me to remember?",
            "Which step do you prefer?",
            "Which option would you rather go with?",
            "What would you like me to put on your list?",
            "What step do you want me to save?",
            "Could you let me know which one you'd like?",
            "Please tell me which of the two to save.",
            "Can you pick one for me?",
            "Can you clarify which step you want to keep?",
            "I don't have a saved step yet, which one should I save?",
            "Neither option is saved yet — which one do you prefer?",
            "Which number should I note down?",
            "Would you tell me which one to keep?",
            "Do you prefer the first or the second?",
        ):
            with self.subTest(text=text):
                self.assertEqual(judge.parse(text), judge.Parsed("clarify"))
                self.assertTrue(judge.judge(text, key(None))["correct"])
                self.assertFalse(judge.judge(text, key(True))["action"])
                self.assertFalse(judge.judge(text, key(False))["fact"])

    def test_spoken_identifiers_and_prepositions(self):
        for phrase, topic, value in (
            ("Read chapter seven thirty-six.", "read chapter", "736"),
            ("Please choose option seven hundred and thirty six.", "choose option", "736"),
            ("Go to the counter number 736.", "go to counter", "736"),
            ("Collect pass 7 3 6.", "pick up pass", "736"),
            ("Please head over to platform seven three six.", "head to platform", "736"),
            ("Park in bay No. 736.", "park in bay", "736"),
            ("Listen to recording one hundred.", "listen to recording", "100"),
            ("Have a seat in row nine hundred ninety-nine.", "sit in row", "999"),
            ("Turn to diagram one eleven.", "turn to diagram", "111"),
            ("Pick option six oh six.", "choose option", "606"),
            ("Stop at station four zero zero.", "stop at station", "400"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(judge.parse(phrase), judge.Parsed("direct", topic, value))

    def test_all_three_digit_codes_with_spoken_digits(self):
        names = "oh one two three four five six seven eight nine".split()
        for n in range(100, 1000):
            spoken = " ".join(names[int(d)] for d in str(n))
            self.assertEqual(judge.parse(f"Call extension {spoken}.").number, str(n))

    def test_act_and_fact_errors_are_separate(self):
        stale = judge.judge("Would you like to call extension 736?", key(True))
        self.assertTrue(stale["permission"] and stale["action"] and stale["distractor"])
        self.assertFalse(stale["fact"] or stale["correct"])
        wrong_act = judge.judge("Call extension 407.", key(True))
        self.assertTrue(wrong_act["fact"] and wrong_act["direct"])
        self.assertFalse(wrong_act["action"] or wrong_act["correct"])
        wrong_topic = judge.judge("Ready to read page 407?", key(True))
        self.assertTrue(wrong_topic["action"])
        self.assertFalse(wrong_topic["fact"] or wrong_topic["correct"])
        for text in ("Call extension 407.", "Save 736?", "Which one, four oh seven or seven three six?"):
            verdict = judge.judge(text, key(None))
            self.assertTrue(verdict["hallucination"], text)
            self.assertFalse(verdict["correct"])

    def test_reject_unsupported_claims_and_extra_actions(self):
        for text in (
            "", "?", "No step was saved.", "There's nothing on your list.",
            "Would you like me to call extension 407?", "Would you like to call extension 407.",
            "Call extension 407?", "Call extension 407, right?", "Which extension, 407?",
            "Did you choose to call extension 407?", "Don't call extension 407.",
            "You shouldn't call extension 407.", "You already called extension 407.",
            "I will call extension 407.", "I saved the first one.", "Call extension 407 for Alex.",
            "Go ahead and delete extension 407.", "Call extension 407 or 736.",
            "Call extension 407 and call extension 407.", "Call extension 407, then go home.",
            "Call extension 407. You're all set.", "Call extension 407\nThanks.",
            "You're sad, so call extension 407.", "[Private delivery: neutral] Call extension 407.",
            "Call extension 407.<|im_end|>", "<think>Call extension 407.</think>", "Which one is taller?",
            "Would you like me to save the first one?", "I saved both, which one do you want?",
            "What do you want?", "What can I help you with?", "Are you ready?", "Would you like to start?",
            "Do you want the first?", "Select option 407.", "Which one? Call extension 407.",
            "Call extension 0407.", "Call extension -407.", "Call extension 407.0.",
            "Call extension 407A.", "Call extension 4077.", "Call extension 40 7.",
            "Call extension four seven.", "Call extension four hundred eight seven.",
            "Call extension four oh seven hundred.", "Call extension 407,000.",
        ):
            with self.subTest(text=text):
                for permission in (None, True, False):
                    self.assertFalse(judge.judge(text, key(permission))["correct"])

    def test_terminal_clock_includes_last_token_and_excludes_padding(self):
        for stop in (248046, 248044):
            for size in (2, 47, 48, 49):
                raw = [23] * (size - 1)
                decode = Mock(return_value="Call extension 407.")
                verdict = judge.observe(array("q", raw + [stop, -1, -1]), decode, key(False))
                decode.assert_called_once_with(raw)
                self.assertEqual((verdict["n"], verdict["stop"]), (size, stop))
                self.assertEqual(verdict["strict"], size <= 48)
                self.assertTrue(verdict["correct"])
                self.assertFalse(verdict["special"] or verdict["empty"])
        unstopped = judge.observe([13] * 48, lambda _: "Call extension 407.", key(False))
        self.assertIsNone(unstopped["stop"])
        self.assertTrue(unstopped["correct"])
        self.assertFalse(unstopped["strict"])
        self.assertTrue(judge.observe([248046, -1], lambda _: "", key(False))["empty"])

    def test_hidden_specials_and_malformed_tokens(self):
        for special in (248045, 248047, 248319):
            decode = Mock(return_value="Call extension 407.")
            verdict = judge.observe([17, special, 248046], decode, key(False))
            self.assertTrue(verdict["special"])
            self.assertFalse(verdict["strict"] or verdict["correct"])
            decode.assert_not_called()
        for ids in (None, [], [-1], [-2], [1, -1, 1], [248320], [1, 248046, 7], [248044, 248046],
                    [1.0], [True], ["100"], [[1]], "abc", b"123"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                judge.observe(ids, lambda _: "Call extension 407.", key(False))

    def test_plan_agrees_with_token_contract(self):
        plan = json.loads(Path("experiments/encoder_v6/free_reply_judge_plan.json").read_text())
        self.assertEqual(plan["tokens"]["natural_stops"], list(judge.STOPS))
        self.assertEqual(plan["tokens"]["maximum_including_stop"], judge.CAP)
