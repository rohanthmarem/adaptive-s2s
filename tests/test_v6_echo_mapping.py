import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import v6_echo_mapping as mapping


def case(n, cue="happy-toned expressive voice"):
    row = {
        "case_id": f"private_case_{n}",
        "speaker_gender": "Female",
        "spoken_info": cue,
        "topic": "private topic",
        "a_private_utterance": f"private sentence {n}",
        "b_private_history": "private context",
        "c_private_alternative_cue": "sad-toned expressive voice",
        "d_private_marker": f"private detail {n}",
    }
    for role in ("target", "neutral", "alternative"):
        row[role + "_response"] = [f"private {role} answer {n} {i}" for i in range(5)]
        row[role + "_audio_info"] = {
            role + "_input_audio_file": f"female/private_{n}_{role}.wav",
            role + "_response_audio_file": "private response.wav",
            role + "_private_attribute": row["a_private_utterance"],
            "tts_prompt": "private direction",
        }
    return row


def blob(raw):
    prefix = f"blob {len(raw)}\0".encode()
    return hashlib.sha1(prefix + raw, usedforsecurity=False).hexdigest()


def staged_inputs(folder, stack):
    root = Path(folder).resolve()
    raw = json.dumps([case(1)]).encode()
    plan = json.loads(mapping.PLAN.read_bytes())
    lock = plan["stage_a"]
    lock["source_sha256"] = mapping.sha256(raw)
    lock["unique_cases"] = 1
    lock["distinct_input_paths"] = 3
    source_plan = {
        "release": {
            "revision": lock["release_revision"],
            "bytes": len(raw),
            "sha256": lock["source_sha256"],
            "git_blob": blob(raw),
        }
    }
    stack.enter_context(
        patch.multiple(
            mapping.source, SOURCE=root / "source", PLAN=root / "a-plan", OUTPUT=root / "a-receipt"
        )
    )
    stack.enter_context(patch.multiple(mapping, PLAN=root / "b-plan", OUTPUT=root / "b-receipt"))
    mapping.source.SOURCE.write_bytes(raw)
    mapping.source.PLAN.write_text(json.dumps(source_plan))
    mapping.source.OUTPUT.write_text(json.dumps(mapping.source.summary()))
    lock["plan_sha256"] = mapping.sha256(mapping.source.PLAN.read_bytes())
    lock["receipt_git_blob"] = blob(mapping.source.OUTPUT.read_bytes())
    mapping.PLAN.write_text(json.dumps(plan))
    return plan


class EchoMappingTest(unittest.TestCase):
    def test_anonymous_columns_and_within_case_equalities_never_resolve_a_transcript(self):
        rows = [case(1), case(2, "angry-toned expressive voice")]
        rows[0]["neutral_audio_info"]["neutral_private_attribute"] = "PRIVATE sentence 1!"
        facts = mapping.audit(rows)
        fields = facts["columns"]
        self.assertEqual(fields["root_1"]["distinct"], 2)
        self.assertIn("utterance", fields["root_1"]["markers"])
        self.assertIn("history", fields["root_2"]["markers"])
        self.assertEqual(fields["root_3"]["taxonomy"]["sad"], 2)
        self.assertEqual(fields["root_1"]["matches"]["neutral_aux"], {"exact": 1, "normalized": 2})
        self.assertEqual(fields["target_aux"]["matches"]["alternative_aux"]["exact"], 2)
        self.assertFalse(facts["transcript_verified"])
        self.assertFalse(facts["ready_for_scoring"])
        self.assertNotIn("private", json.dumps(facts))
        self.assertNotIn(".wav", json.dumps(facts))
        reversed_rows = [{k: row[k] for k in reversed(row)} for row in reversed(rows)]
        self.assertEqual(facts, mapping.audit(reversed_rows))

    def test_inconsistent_extra_keys_do_not_shift_anonymous_columns(self):
        a, b = case(0), case(1)
        b["z_private_secret"] = b.pop("a_private_utterance")
        facts = mapping.audit([a, b])
        self.assertFalse(facts["stable_layout"]["root"])
        self.assertFalse(any(key.startswith("root_") for key in facts["columns"]))
        self.assertNotIn("secret", json.dumps(facts))

    def test_only_exact_public_cues_enter_supported_counts(self):
        cues = (
            "happy-toned expressive voice",
            "sad-toned expressive voice",
            "angry-toned expressive voice",
            "disgust-toned expressive voice",
            "sound of happy music",
            "happy",
            "private undocumented",
            "male",
        )
        rows = [case(i, cue) for i, cue in enumerate(cues)]
        audit = mapping.audit(rows)
        self.assertEqual(audit["cases"], 8)
        self.assertEqual(audit["supported_target_cases"], 3)
        self.assertEqual(audit["spoken_info"]["happy"], 1)
        self.assertEqual(audit["spoken_info"]["disgust"], 1)
        self.assertEqual(audit["spoken_info"]["gender"], 1)
        self.assertEqual(audit["spoken_info"]["other"], 3)
        self.assertEqual(audit["input_paths"], 24)
        self.assertEqual(audit["author_reader_paths_after_neutral_skip"], 23)
        self.assertEqual(audit["by_target"]["angry"]["cases"], 1)
        self.assertNotIn("undocumented", json.dumps(audit))
        self.assertFalse(audit["alternative_cue_verified"])

    def test_exact_normalized_shared_and_cross_case_references_are_separate(self):
        a, b = case(0), case(1)
        a["target_response"][0] = "Don’t take ５."
        a["neutral_response"][2] = " DONT take 5! "
        a["alternative_response"][3] = a["target_response"][0]
        b["target_response"][0] = "don't take 5"
        b["neutral_response"][1] = b["neutral_response"][0]
        b["alternative_response"][3] = "..."
        audit = mapping.audit([a, b])
        tn = audit["pairs"]["target+neutral"]
        self.assertEqual(tn["shared_exact_cases"], 0)
        self.assertEqual(tn["shared_normalized_cases"], 1)
        self.assertEqual(tn["five_each_distinct_and_disjoint"], 0)
        self.assertEqual(audit["pairs"]["target+alternative"]["shared_exact_cases"], 1)
        self.assertEqual(audit["references"]["neutral"]["duplicates_within_role"], 1)
        self.assertEqual(audit["references"]["alternative"]["empty_after_normalization"], 1)
        self.assertEqual(audit["reuse"]["normalized_across_cases"], 1)
        self.assertEqual(audit["reuse"]["cases_affected"], 2)
        self.assertEqual(audit["references"]["target"]["positions"], 10)
        self.assertEqual(audit["references"]["target"]["multiple_distinct"], 2)
        self.assertNotIn("take", json.dumps(audit))

    def test_missing_list_is_retained_and_each_role_pair_is_counted_independently(self):
        a, b, c = case(0), case(1), case(2)
        a["target_response"] = ""
        b["neutral_response"] = "  "
        facts = mapping.audit([a, b, c])
        self.assertEqual(facts["cases"], 3)
        self.assertEqual(facts["references"]["target"]["missing"], 1)
        self.assertEqual(facts["references"]["alternative"]["positions"], 15)
        self.assertEqual(facts["pairs"]["target+neutral"]["both_lists"], 1)
        self.assertEqual(facts["pairs"]["neutral+alternative"]["both_lists"], 2)
        self.assertEqual(facts["pairs"]["target+alternative"]["both_lists"], 2)
        self.assertEqual(facts["by_target"]["happy"]["five_each_distinct_and_disjoint"], 1)
        for invalid in (None, [], "private single", ["go"] * 4, ["go"] * 4 + [4]):
            with self.assertRaises(ValueError) as error:
                mapping.audit([case(4) | {"target_response": invalid}])
            self.assertNotIn("private", str(error.exception))

    def test_actor_directory_is_only_a_proxy_and_missing_paths_fail_closed(self):
        a, b, c = case(0), case(1), case(2)
        b["neutral_audio_info"]["neutral_input_audio_file"] = "male/private.wav"
        c["speaker_gender"] = "private"
        facts = mapping.audit([a, b, c])
        self.assertEqual(facts["actors"]["distinct_metadata_values"], 2)
        self.assertEqual(facts["actors"]["all_directories_match_known_gender"], 1)
        self.assertEqual(facts["pairs"]["target+neutral"]["directory_proxy_matches"], 1)
        self.assertEqual(facts["pairs"]["target+neutral"]["disjoint_with_directory_proxy"], 1)
        self.assertEqual(facts["pairs"]["target+alternative"]["directory_proxy_matches"], 2)
        self.assertFalse(facts["actor_verified"])
        self.assertFalse(facts["audio_verified"])
        b["target_audio_info"]["target_input_audio_file"] = "../private.wav"
        with self.assertRaises(ValueError):
            mapping.audit([b])
        with self.assertRaises(ValueError):
            mapping.audit([a, a])

    def test_replay_binding_rejects_any_stage_a_change_before_reading_payload(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            plan = staged_inputs(folder, stack)
            stack.enter_context(patch.object(mapping, "read_release", side_effect=AssertionError))
            for name in ("reader_sha256", "plan_sha256", "receipt_git_blob", "source_sha256"):
                altered = plan["stage_a"] | {name: "0" * 64}
                with self.assertRaises(ValueError):
                    mapping.verified_rows(plan | {"stage_a": altered})

    def test_repinned_receipt_must_still_match_the_full_inventory(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            plan = staged_inputs(folder, stack)
            old = mapping.source.OUTPUT
            receipt = json.loads(old.read_bytes())
            receipt["actor_verified"] = True
            old.write_text(json.dumps(receipt))
            plan["stage_a"]["receipt_git_blob"] = blob(old.read_bytes())
            with self.assertRaisesRegex(ValueError, "inventory"):
                mapping.verified_rows(plan)

    def test_cli_only_emits_safe_aggregates_and_verifies_without_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            staged_inputs(folder, stack)
            output = mapping.OUTPUT
            stack.enter_context(patch("socket.socket", side_effect=AssertionError))
            stdout = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            mapping.main([])
            first = output.read_bytes()
            mapping.main(["--verify"])
            self.assertEqual(output.read_bytes(), first)
            self.assertNotIn("private", first.decode() + stdout.getvalue())
            with self.assertRaises(FileExistsError):
                mapping.main([])
            output.write_bytes(first + b" ")
            with self.assertRaises(ValueError):
                mapping.main(["--verify"])
