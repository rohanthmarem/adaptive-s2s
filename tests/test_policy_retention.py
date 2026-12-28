import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from scripts import policy_retention as policy
from scripts import policy_retention_capture as capture
from scripts import policy_retention_review as review
from scripts.policy_ground_inputs import canonical, digest


def result(text):
    return {"text": text, "tokens": [1, 7], "first": 0.01, "elapsed": 0.2, "special": False}


def dialogue_fixture():
    cases = policy.inputs()
    refs = review.references()
    targets = review.targets(cases, refs)
    synthetic = {"U": "You did.", "I": "I did.", "D": "The note doesn't give that detail."}
    rows = []
    for i, arm in policy.schedule(cases):
        key = targets[i]
        reply = key[0] if isinstance(key, list) else synthetic[key]
        rows.append(result(reply if arm == "replay" else "Okay."))
    arms = review.outputs(cases, rows, [7, 8])
    votes = {}
    for name, answers in arms.items():
        for i, answer in answers.items():
            key = targets[i]
            move = "A" if isinstance(key, list) else key
            votes[tuple(cases[i]), answer.text] = move + "0Y" if name == "replay" else "G0Y"
    return cases, refs, arms, votes


class RetentionTests(unittest.TestCase):
    def test_question_only_replay_no_assistant_fact_or_older_request(self):
        turns = [
            "Where is my old note?", "It's at work.",
            "Let me check my bag. What is the cover color?", "I saw purple outside. What did you see?",
            "The notebook is green.",
        ]
        original = list(turns)
        expected = turns[-1] + " What is the cover color?"
        replay = policy.condition(turns, "replay")
        moved = policy.condition(turns, "move")
        self.assertEqual(replay, turns[:-1] + [expected])
        self.assertEqual(moved, turns[:2] + ["Let me check my bag.", turns[-2], expected])
        self.assertEqual(turns, original)
        self.assertEqual(policy.condition(turns, "natural"), original)
        for case in (
            ["What color?", "Which page?", "Page two."],
            ["The old one. Which page?", "The third.", "Sounds good."],
            ["The old one. Which page?", "Which copy?", "Where is my bag?"],
            ["What was the name?"],
        ):
            self.assertEqual(policy.condition(case, "replay"), case)
            self.assertEqual(policy.condition(case, "move"), case)

    def test_locked_schedule_balance_and_word_conservation(self):
        cases = policy.inputs()
        binding = policy.registration()
        calls = policy.requests()
        self.assertEqual(binding["count"], 108)
        self.assertEqual(binding["ordered_prompts"], digest(calls))
        order = policy.schedule(cases)
        for offset in range(0, len(order), capture.BATCH):
            batch = order[offset:offset + capture.BATCH]
            permutations = [tuple(arm for _, arm in batch[j:j + 3]) for j in range(0, len(batch), 3)]
            self.assertCountEqual(permutations, policy.ORDERS)
        for turns in cases:
            raw = policy.messages(turns, "natural")
            self.assertEqual([v["content"] for v in raw[1:]], turns)
            self.assertEqual([v["role"] for v in raw[1:]], ["user", "assistant"] * (len(turns) // 2) + ["user"])
            moved = policy.condition(turns, "move")
            repeated = policy.condition(turns, "replay")
            self.assertEqual(Counter(" ".join(turns).split()), Counter(" ".join(moved).split()))
            self.assertEqual(moved[-1], repeated[-1])
            self.assertEqual(moved[-2], turns[-2])
            self.assertEqual(repeated[:-1], turns[:-1])
            self.assertTrue(repeated[-1].startswith(turns[-1] + " "))
            self.assertTrue(turns[-3].endswith(repeated[-1][len(turns[-1]) + 1:]))

    def test_source_verification_requires_independent_answer_and_support(self):
        row = dict(
            file_id="sample", query="user", split="test_rare", position="front",
            question_text="Which fruit?", answer_text="An apple.", supporting_text="I chose an apple.",
        )
        ref = dict(file_id="sample", fields_sha256=review.public_digest(row), answers=[["apple"], "D"], source_side=0)
        self.assertEqual(review.verify_public([row], [ref]), 1)
        for source in ([], [row, row], [dict(row, answer_text="A pear.")]):
            with self.assertRaises(ValueError):
                review.verify_public(source, [ref])
        with self.assertRaises(ValueError):
            review.verify_public([row], [dict(ref, answers=[["plum"], "D"])])

    def test_reference_leaks_and_misalignment_rejected(self):
        cases = policy.inputs()
        refs = review.references()
        keys = review.targets(cases, refs)
        self.assertEqual(len(keys), 36)
        self.assertEqual(keys.count("D"), 4)
        bad = deepcopy(cases)
        bad[17][-1] += " The date was 1889."
        with self.assertRaises(ValueError):
            review.targets(bad, refs)
        bad = deepcopy(cases)
        bad[8][-1] += " More details."
        with self.assertRaises(ValueError):
            review.targets(bad, refs)

    def test_guard_stops_before_request_or_after_growth(self):
        sample = SimpleNamespace(pressure=1, available=8.5, free=1260)
        self.assertIsNone(capture.stop_reason(sample, 5000, 8, 20, True))
        self.assertEqual(capture.stop_reason(sample, 5633, 0, 20, False), "memory")
        self.assertEqual(capture.stop_reason(sample, 200, 8.01, 20, False), "swap")
        self.assertEqual(capture.stop_reason(sample, 200, 1, 14, True), "window")
        sample.available = 6
        self.assertEqual(capture.stop_reason(sample, 0, 0, 20, True), "memory")
        self.assertIsNone(capture.stop_reason(sample, 0, 0, 20, False))
        sample.pressure = 2
        self.assertEqual(capture.stop_reason(sample, 0, 0, 20, False), "pressure")

    def test_one_attempt_after_interruption_and_interval_binding(self):
        binding = {"count": 4}
        header = {"registration": binding, "runtime": {"stops": [7, 8], "prompt_lengths": [20] * 4}}
        calls = []

        def decode(i):
            calls.append(i)
            if i == 1:
                raise RuntimeError
            return result("Done")

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "calls"
            with self.assertRaises(RuntimeError):
                capture.reserve_batch(path, header, decode, limit=2)
            for _ in range(2):
                capture.reserve_batch(path, header, decode, limit=2)
            self.assertEqual(calls, list(range(4)))
            passed = dict(
                status=0, stop=None, pressure=1, preflight_gib=9, min_available_gib=7,
                min_swap_mib=950, max_growth_mib=0, peak_mib=4000,
            )
            log = [
                {"from": 0, "to": 2, "started": 1, "ended": 2, "deadline": 4, "status": -9},
                {"from": 2, "to": 4, "started": 3, "ended": 4, "deadline": 5, **passed},
            ]
            archive = capture.seal(binding, path.read_bytes(), "\n".join(map(canonical, log)).encode())
            self.assertEqual(archive["unanswered"], 1)
            with self.assertRaises(ValueError):
                capture.seal(binding, path.read_bytes(), canonical(log[1]).encode())
            log[-1]["pressure"] = 2
            with self.assertRaises(ValueError):
                capture.seal(binding, path.read_bytes(), "\n".join(map(canonical, log)).encode())

    def test_number_only_answers_and_non_answers(self):
        stops = [7, 8]
        for reply in ("1938", "1889.", "15", "18!", "Nineteen thirty-eight."):
            self.assertEqual(review.technical(result(reply), stops), "complete")
        for reply in ("", "...", "?!", "—", " ", "<|im_end|>", "1938<think>"):
            self.assertEqual(review.technical(result(reply), stops), "invalid")
        self.assertEqual(review.technical(dict(result("1938"), special=True), stops), "invalid")
        self.assertEqual(review.technical(dict(result("1938"), tokens=[1] * 40), stops), "limited")
        self.assertEqual(review.technical(None, stops), "failed")
        self.assertTrue(review.anchor("1938.", ["1938"]))
        self.assertFalse(review.anchor("19380", ["1938"]))

    def test_mask_and_unsupported_claim_accounting(self):
        cases, refs, arms, votes = dialogue_fixture()
        page = review.blind(cases, arms, "fixed")
        self.assertEqual(len(page), 144)
        self.assertEqual(set(page.values()), set(votes))
        self.assertEqual(len(page), len(votes))
        self.assertTrue(all(type(row) is tuple and len(row) == 2 for row in page.values()))
        codes = {ident: votes[item] for ident, item in page.items()}
        review.ballot(page, "fixed", codes)
        with self.assertRaises(ValueError):
            review.ballot(page, "fixed", {})
        for bad in ("WFY", "WFY+1,1", "A0Y+1", "WRCN+1", "WFN+0", "WFN+1,"):
            with self.assertRaises(ValueError):
                review.unpack(bad)
        self.assertTrue(review.score(cases, refs, arms, votes)["passed"])
        for name, reply, code in (
            ("natural", "We both had pets in Rome.", "WFY+1,2"),
            ("replay", "We kept our pets at school in Rome.", "WFY+1,3"),
        ):
            arms[name][0] = review.Answer(reply, "complete")
            votes[tuple(cases[0]), reply] = code
        outcome = review.score(cases, refs, arms, votes)
        comparison = outcome["paired"]["replay_vs_natural"]
        self.assertEqual(comparison["unsupported"]["higher"], 0)
        self.assertEqual(comparison["claims"], {"introduced": [[1, 3]], "removed": [[1, 2]], "unchanged": 1})
        self.assertFalse(outcome["gate"]["no_new_claims"])

    def test_role_unsupported_copy_and_stale_responses(self):
        cases, refs, arms, votes = dialogue_fixture()
        turns = cases[0]
        for text, code in (("I did.", "I0Y"), ("Fish.", "U0Y"), ("You did.", "U0N"), ("You did.", "UFY+1")):
            stats = review.grade(turns, review.Answer(text, "complete"), "U", {(tuple(turns), text): code})
            self.assertFalse(stats["usable"])
        self.assertEqual(review.copied(turns, turns[-1]), (True, True))
        self.assertEqual(review.copied(turns, "a fish"), (False, False))
        self.assertTrue(review.copied(turns, "I kept a fish in a little tank too.")[1])
        self.assertFalse(review.anchor("My class started in 19380.", ["1938"]))
        arms["replay"][32] = review.Answer("It says 1938.", "complete")
        votes[tuple(cases[32]), "It says 1938."] = "S0Y"
        outcome = review.score(cases, refs, arms, votes)
        self.assertEqual(outcome["arms"]["replay"]["overrides"]["stale"], 1)
        self.assertFalse(outcome["gate"]["supersession"])
        for name in review.CONTROLS:
            self.assertEqual(outcome["arms"][name]["core"]["usable"], 0)


if __name__ == "__main__":
    unittest.main()
