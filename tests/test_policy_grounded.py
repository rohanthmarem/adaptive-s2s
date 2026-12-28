import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import policy_grounded as study
from scripts import policy_grounded_author as author


def sample():
    def clip(prompt, label, reply):
        return {
            "system_prompt": "Speak briefly.",
            "history": [{"role": "assistant", "text": "How can I help?"}],
            "script_text": prompt,
            "split": "train",
            "delivery": label,
            "target_reply": reply,
            "audio_path": "excluded",
            "speaker": "excluded",
            "allowed_action": "excluded",
        }

    return {
        "clips": [
            clip("Which day?", "neutral", "Name a day."),
            clip("Which day?", "happy", "The booking is done."),
            clip("Which day?", "sad", "We can pause."),
            clip("Which day?", "neutral", "Name a day."),
            clip("Which day?", "happy", "The booking is done."),
            clip("Which room?", "neutral", "Pick a room."),
            clip("Which room?", "angry", "I can wait."),
        ],
        "pairs": [(0, 1), (0, 2), (3, 4), (5, 6)],
    }


def scores(payload):
    rows = author.records(payload["audit_input.jsonl"])
    return [
        dict(id=r["id"], move="Q", fact="0", natural=True, issues=[])
        if r["reply"] != "Name a day."
        else dict(id=r["id"], move="U", fact="F", natural=False, issues=["a day"])
        for r in rows
    ]


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.panel = sample()
        self.payload = study.packets(self.panel, "1" * 64)

    def test_isolated_inputs_and_weighted_recount(self):
        inputs = author.records(self.payload["author_input.jsonl"])
        self.assertEqual(len(inputs), 2)
        self.assertEqual(author.check_inputs(inputs), sorted(map(author.context_id, inputs)))
        self.assertNotIn(b"excluded", author.lines(inputs))
        masked = author.records(self.payload["audit_input.jsonl"])
        self.assertEqual(len(masked), 5)
        for row in masked:
            self.assertEqual(set(row), {"id", "history", "script_text", "reply"})
            self.assertNotIn(row["reply"].encode(), author.lines(inputs))
        totals = study.audit_counts(self.payload, scores(self.payload), self.panel)
        self.assertEqual([totals[k]["n"] for k in ("cells", "clips", "exposures")], [5, 7, 8])
        self.assertEqual([totals[k]["any_fact"] for k in ("cells", "clips", "exposures")], [1, 2, 3])
        self.assertEqual(totals["exposures"]["focused_safe"], 5)
        self.assertEqual(totals["neutral_exposures"]["any_fact"], 3)
        self.assertEqual(totals["expressive_exposures"]["any_fact"], 0)
        self.assertEqual(totals["pairs"]["neutral_flagged_expressive_clear"], 3)
        self.assertEqual(totals["pairs"]["neutral_clear_expressive_clear"], 1)

    def test_secret_permutation_is_repeatable_and_separate(self):
        self.assertEqual(self.payload, study.packets(sample(), "1" * 64))
        other = study.packets(sample(), "2" * 64)
        self.assertEqual(self.payload["author_input.jsonl"], other["author_input.jsonl"])
        self.assertNotEqual(self.payload["audit_input.jsonl"], other["audit_input.jsonl"])

    def test_context_binds_role_history_system_and_exact_text(self):
        row = author.records(self.payload["author_input.jsonl"])[0]
        for field in ("system_prompt", "script_text", "history"):
            altered = deepcopy(row)
            if field == "history":
                altered[field][0]["role"] = "user"
            else:
                altered[field] += " "
            with self.assertRaises(author.ContractError):
                author.check_inputs([altered])

    def test_bad_splits_unpaired_clips_and_extraneous_history(self):
        for field, change in (
            ("split", "val"),
            ("history", [{"role": "user", "text": "OK", "target_reply": "excluded"}]),
            ("target_reply", "Changed."),
            ("script_text", "Name a day."),
        ):
            broken = sample()
            broken["clips"][0][field] = change
            with self.assertRaises(author.ContractError):
                study.inventory(broken)
        self.panel["pairs"].pop()
        with self.assertRaises(author.ContractError):
            study.inventory(self.panel)

    def test_changed_partition_stops_before_parsing(self):
        with self.assertRaisesRegex(author.ContractError, "Split bytes"):
            study.checked_panel("train", b"!", {"size": 1, "sha256": author.digest(b"?")}, "unused")
        with self.assertRaisesRegex(author.ContractError, "Unregistered"):
            study.checked_panel("test", b"!", {}, "unused")

    def test_rejects_fabricated_proof_and_missing_grades(self):
        grades = scores(self.payload)
        invalid = [grades[::-1], grades[:-1], [grades[1], *grades[1:]]]
        for update in (
            {"fact": "0", "issues": ["unsupported"]},
            {"fact": "F", "issues": ["unseen span"]},
            {"fact": "?", "issues": []},
            {"natural": 1}, {"move": "QU"}, {"flag": True},
        ):
            invalid.append([grades[0] | update, *grades[1:]])
        for entries in invalid:
            with self.assertRaises(author.ContractError):
                study.audit_result(self.payload, entries)

    def test_crosswalk_cannot_reuse_clip_positions(self):
        mapping = author.parse(self.payload["crosswalk.json"])
        first, second = list(mapping["mapping"].values())[:2]
        first["clips"][0] = second["clips"][0]
        self.payload["crosswalk.json"] = author.encoded(mapping)
        with self.assertRaises(author.ContractError):
            study.audit_result(self.payload, scores(self.payload))

    def test_publication_preserves_first_receipt(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "record.json"
            study.write_once(path, b"first")
            study.write_once(path, b"first")
            with self.assertRaises(author.ContractError):
                study.write_once(path, b"second")
            self.assertEqual(path.read_bytes(), b"first")

    def test_epoch_two_and_matching_bytes_are_mandatory(self):
        raw = b"fixture"
        base = {
            "job": "f" * 32,
            "arms": {"paired": {"epoch": 2, "parameters": 1981184, "projection": 346880, "replay_error": 0}},
            "outputs": {"paired.pt": author.digest(raw)},
        }
        with patch.object(study, "file_digest", return_value=author.digest(raw)), patch.object(
            study.Path, "stat", return_value=SimpleNamespace(st_size=len(raw)),
        ):
            self.assertEqual(study.verify_checkpoint(base)["bytes"], len(raw))
            base["outputs"]["paired.pt"] = "0" * 64
            with self.assertRaisesRegex(author.ContractError, "artifact"):
                study.verify_checkpoint(base)
            base["arms"]["paired"]["epoch"] = 1
            with self.assertRaisesRegex(author.ContractError, "epoch-two"):
                study.verify_checkpoint(base)


class WordTokenizer:
    def __init__(self):
        self.words = []

    def token_to_id(self, name):
        return 0 if name == "<|im_end|>" else None

    def get_added_tokens_decoder(self):
        return {0: "<|im_end|>"}

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        ids = []
        for word in text.split():
            if word not in self.words:
                self.words.append(word)
            ids.append(self.words.index(word) + 1)
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        return " ".join(self.words[i - 1] for i in ids)


class AuthorTests(unittest.TestCase):
    def setUp(self):
        self.inputs, _ = study.inventory(sample())
        self.tokenizer = WordTokenizer()
        tails = {
            "neutral": "I can wait.", "happy": "Let's get started.",
            "angry": "We can restart.", "sad": "Take your time.",
        }
        self.draft = [
            {"id": item["id"], "core": "Which one?", "tails": {d: tails[d] for d in item["deliveries"]}}
            for item in self.inputs
        ]

    def compile(self):
        return author.compile_rows(self.inputs, self.draft, self.tokenizer)

    def test_checked_whole_orders_and_im_end(self):
        result = self.compile()
        self.assertEqual(len(result), 5)
        for seq in result.values():
            self.assertEqual(set(seq), set(author.ORDERS))
            self.assertTrue(all(len(y) == 6 and y[-1] == 0 for y in seq.values()))
            self.assertEqual(seq["core_first"][:2], seq["core_last"][-3:-1])
            self.assertEqual(seq["core_first"][2:-1], seq["core_last"][:-3])

    def test_both_order_lengths_are_checked(self):
        original = self.tokenizer.encode

        def unequal(text, add_special_tokens):
            result = original(text, add_special_tokens)
            if text.endswith(" Which one?"):
                result.ids.append(999)
            return result

        old_decode = self.tokenizer.decode

        def decode(ids, skip_special_tokens):
            return old_decode([i for i in ids if i != 999], skip_special_tokens)

        self.tokenizer.encode = unequal
        self.tokenizer.decode = decode
        with self.assertRaisesRegex(author.ContractError, "both orders"):
            self.compile()

    def test_unequal_tails_repeated_content_control_tokens_and_cap(self):
        for bad in ("We can wait here.", "Which one?", "<|audio_pad|> Try now.", "Too  many spaces.", "Blank"):
            self.draft[0]["tails"]["neutral"] = bad
            with self.assertRaises(author.ContractError):
                self.compile()
        self.draft[0]["tails"]["neutral"] = "I can wait."
        self.draft[0]["core"] = "Very " * 40 + "long."
        with self.assertRaisesRegex(author.ContractError, "40 tokens"):
            self.compile()

    def test_only_represented_labels_in_original_context_order(self):
        self.draft.reverse()
        with self.assertRaises(author.ContractError):
            self.compile()
        self.draft.reverse()
        self.draft[0]["tails"]["fearful"] = "Are you safe?"
        with self.assertRaises(author.ContractError):
            self.compile()
        self.draft.pop(0)
        with self.assertRaises(author.ContractError):
            self.compile()

    def test_duplicate_json_keys_and_extra_columns(self):
        with self.assertRaises(author.ContractError):
            author.records(b'{"id":"a","id":"b"}\n')
        self.draft[0]["target_reply"] = "excluded"
        with self.assertRaises(author.ContractError):
            self.compile()


if __name__ == "__main__":
    unittest.main()
