import io
import unittest
import wave
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_score as score

REGIONS = ["usa", "kenya", "ind_s"]
RULES = {
    "regions": REGIONS,
    "salt": "test/",
    "dev": 60,
    "test": 90,
    "test_cross_region_questions": 12,
}


def candidates():
    return {
        split: [
            {
                "row": offset + i,
                "question": panel.digest(f"question-{offset + i}"),
                "readers": {region: offset + j for j, region in enumerate(REGIONS)},
            }
            for i in range(100)
        ]
        for split, offset in (("dev", 0), ("test", 100))
    }


def audio(frames, channels=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(frames)
    return stream.getvalue()


class DisclosureTests(unittest.TestCase):
    def test_previously_exposed_rows_cover_both_panels_and_explicit_exclusions(self):
        _, ledger, protocol = panel.sources()
        rows = panel.exclusions(ledger, protocol)
        self.assertEqual(len(rows), 212)
        self.assertEqual(rows, panel.prior_rows(ledger))
        self.assertTrue(set(range(7)) <= rows)
        self.assertTrue({int(k) for k in protocol["selection"]["exclude"]} <= rows)

    def test_previously_captured_hashes_are_available_for_collision_checks(self):
        original, replay = panel.prior_audio()
        self.assertEqual((len(original), len(replay)), (144, 75))
        self.assertTrue(all(len(s) == 64 for s in original | replay))

    def test_regrouped_row_ids_change_the_receipt(self):
        _, ledger, _ = panel.sources()
        ledger["screening"][0]["dev"][0] = 2
        with self.assertRaises(ValueError):
            panel.prior_rows(ledger)

    def test_metadata_projection_never_requests_reference_column(self):
        class Metadata:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, columns, use_threads):
                self.args = columns, use_threads
                return self

            def column(self, i):
                return self

            def to_pylist(self):
                return ["A synthetic question"]

        fake = Metadata()
        self.assertEqual(panel.questions(fake), ["A synthetic question"])
        self.assertEqual(fake.args, (["prompt"], False))

    def test_reference_materialization_touches_only_released_rows(self):
        access = []

        class Batch:
            num_rows = 1

            def __init__(self, i):
                self.i = i

            def to_pylist(self):
                access.append(self.i)
                return [{"reference": str(self.i)}]

        class Table:
            def iter_batches(self, **kwargs):
                self.args = kwargs
                return [Batch(i) for i in range(4)]

        table = Table()
        expected = {1: {"reference": "1"}, 3: {"reference": "3"}}
        self.assertEqual(score.reference_batches(table, {1: "q", 3: "r"}, False), expected)
        self.assertEqual((access, table.args["columns"]), ([1, 3], ["reference"]))

    def test_held_labels_require_locked_decisions_and_original_cohort(self):
        clips = [{"split": "test"}]
        with patch.object(score, "subset", return_value=clips), patch.object(
            score, "verify_decisions", side_effect=PermissionError
        ) as guard:
            with self.assertRaises(ValueError):
                score.labels("test", [])
            guard.assert_not_called()
            with self.assertRaises(PermissionError):
                score.labels("test", clips)
            guard.assert_called_once()


class SelectionTests(unittest.TestCase):
    def test_three_region_assignments_and_overlap_are_fixed_before_outcomes(self):
        pool = candidates()
        rows = panel.choose(pool, RULES)
        panel.validate(rows, RULES, set())
        self.assertEqual(len(rows), 174)
        for split, n in (("dev", 20), ("test", 30)):
            primaries = [r for r in rows if r["primary"] and r["split"] == split]
            self.assertEqual(Counter(r["region"] for r in primaries), dict.fromkeys(REGIONS, n))
        cross = [r for r in rows if not r["primary"]]
        self.assertEqual(len({r["question"] for r in cross}), 12)
        self.assertEqual(Counter(r["region"] for r in cross), dict.fromkeys(REGIONS, 8))
        for group in pool.values():
            group.reverse()
            for item in group:
                item["reference"] = "synthetic value never to be exposed"
        self.assertEqual(rows, panel.choose(pool, RULES))
        self.assertFalse(any("reference" in row for row in rows))

    def test_description_counts_only_primary_question_families(self):
        rows = panel.choose(candidates(), RULES)
        prompts = ["A synthetic secret?" if i < 100 else "When is it?" for i in range(200)]
        summary = panel.composition(rows, prompts)
        self.assertEqual(summary["test"]["prompt_families"], {"when": 90})
        self.assertEqual(summary["dev"]["prompt_families"], {"other": 60})
        self.assertNotIn("secret", panel.packed(summary))

    def test_repeated_pcm_or_misassigned_key_is_rejected(self):
        payload = audio(b"\1\0" * 30)
        rows = [{"key": k, "row": i, "region": "usa"} for i, k in enumerate(("one", "two"))]
        with patch.object(panel, "payloads", return_value=[(0, payload), (1, payload)]), patch.object(
            panel, "checked"
        ):
            with self.assertRaisesRegex(ValueError, "Duplicate selected PCM"):
                panel.bind_pcm(rows, ["usa"], False)
        rows = panel.choose(candidates(), RULES)
        rows[0]["key"] = "tampered"
        with self.assertRaises(ValueError):
            panel.validate(rows, RULES, set())

    def test_source_identity_cannot_bypass_prior_audio_exclusions(self):
        sound = audio(b"\x03\x00" * 30)
        info = panel.audio_info(sound)
        record = [{"key": "new-key", "region": "usa", "row": 7}]
        for exclusions in (({info["pcm"]}, set()), (set(), {info["wav"]})):
            with patch.object(panel, "payloads", return_value=[(7, sound)]):
                with self.assertRaisesRegex(ValueError, "Prior recording"):
                    panel.bind_pcm(record, ["usa"], False, excluded=exclusions)

    def test_malformed_pcm_is_never_interpreted_as_speech(self):
        valid = audio(b"\x01\x00" * 80)
        self.assertEqual(panel.audio_info(valid)["frames"], 80)
        for blob in (audio(bytes(64)), valid[:-1], audio(b"\1\0" * 30, 2)):
            with self.assertRaises(ValueError):
                panel.audio_info(blob)

    def test_insufficient_questions_never_shorten_test(self):
        pool = candidates()
        pool["test"] = pool["test"][:89]
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            panel.choose(pool, RULES)

    def test_no_repeated_questions_leaks_or_reader_overlap(self):
        rows = panel.choose(candidates(), RULES)
        with self.assertRaises(ValueError):
            panel.validate(rows, RULES, {rows[0]["row"]})
        broken = deepcopy(rows)
        broken[-1]["reader"] = broken[0]["reader"]
        with self.assertRaisesRegex(ValueError, "Shared"):
            panel.validate(broken, RULES, set())
        with self.assertRaises(ValueError):
            panel.validate(rows + rows[:1], RULES, set())
        with self.assertRaises(ValueError):
            panel.validate([r for r in rows if r["primary"]], RULES, set())

    def test_all_members_of_normalized_and_near_duplicate_groups_are_removed(self):
        texts = [
            "When did THE ferry close?", "When did ferry close",
            "What was the name of that rather famous steamship company?",
            "What was the name of that rather famous steamships company?",
            "Which desert lies in the south?",
        ]
        duplicates, counts = panel.duplicates(texts)
        self.assertEqual(duplicates, {0, 1, 2, 3})
        self.assertEqual(counts, {"normalized": 1, "near": 1})
        self.assertEqual(panel.normalize("ＴＨＥ Red-Boat!"), "red boat")
        self.assertEqual(panel.duplicates(texts[::-1])[0], {1, 2, 3, 4})

    def test_previously_seen_text_blocks_near_copy_even_if_new_id(self):
        prompts = ["When did the ferry close?", "When did ferry close", "How far is Delta?"]
        mapping = {q: ("test", i) for i, q in enumerate(prompts)}
        speakers = {("test", i, r): [(r, "id")] for i in range(3) for r in REGIONS}
        ids = {(r, "id"): i for i, r in enumerate(REGIONS)}
        result, log = panel.pool(prompts, (mapping, speakers, set(), ids), {0}, REGIONS)
        self.assertEqual([r["row"] for r in result["test"]], [2])
        self.assertEqual(log["counts"]["test/duplicate_or_empty"], 1)


if __name__ == "__main__":
    unittest.main()
