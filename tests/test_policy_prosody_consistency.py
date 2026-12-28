import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import policy_prosody as primary
from scripts import policy_prosody_consistency as audit


A = "\U0001f643"
B = "\U0001f60f"
C = "\U0001f641"


def source(key, cue):
    return {
        "file_name": f"never_export_take_{key}",
        "participant_id": "never_export_reader",
        "utterance_id": "never_export_script",
        "transcription": "never_export_words " + cue,
        "emoji": cue,
    }


def make_tables(n=3, cues=(A, B)):
    first, second = [], []
    for i in range(n):
        record = {
            "listener_id": f"never_export_listener_{i}",
            "speaker_id": "never_export_reader",
            "utterance_id": "never_export_script",
            "two_emojis": "yes" if all(cues) else "no",
            "emoji1": cues[0],
            "emoji2": cues[1],
        }
        first.append(dict(record, different_sounding="yes", target="1"))
        second.append(dict(record, similar_sounding="no", is_pass="0", is_correct=str(int(i < 2))))
    return {
        primary.AUDIO_META: [source(i, cue) for i, cue in enumerate(cues)],
        primary.RQ1: first,
        primary.RQ2: second,
    }


class ConsistencyTest(unittest.TestCase):
    def test_bound_protocol_and_initial(self):
        self.assertEqual(primary.digest(audit.PLAN.read_bytes()), audit.PLAN_SHA256)
        self.assertEqual(primary.digest(primary.RESULT.read_bytes()), audit.INITIAL)
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(primary.AuditFailure, "supplement_changed"):
                audit.report()

    def test_source_match_can_be_permuted(self):
        tables = make_tables()
        tables[primary.RQ2][1].update(emoji1=B, emoji2=A)
        report = audit.summarize(tables)
        self.assertEqual(report["original_consistency_survivors"], 1)
        self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 1)
        self.assertEqual(report["extra_conditional_matches_never_promoted"], 0)
        self.assertFalse(report["eligible_for_held_use"])
        self.assertIsNone(report["verified_held_pairs"])
        for text in ("never_export", A, B):
            self.assertNotIn(text, json.dumps(report, ensure_ascii=False))
        reverse = {key: records[::-1] for key, records in tables.items()}
        self.assertEqual(audit.summarize(reverse), report)

    def test_cue_pair_disagreement_across_one_voter(self):
        tables = make_tables()
        tables[primary.RQ1][0]["emoji1"] = C
        report = audit.summarize(tables)
        self.assertEqual(
            report["original_contrast_subset"]["threshold_partition"],
            {"variable_alternative_fields": 1},
        )
        self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 0)

    def test_consistent_wrong_alternatives_do_not_count(self):
        tables = make_tables()
        for key in (primary.RQ1, primary.RQ2):
            for row in tables[key]:
                row["emoji2"] = C
        report = audit.summarize(tables)
        self.assertEqual(
            report["original_contrast_subset"]["threshold_partition"],
            {"source_alternative_mismatch": 1},
        )
        self.assertEqual(report["conditional_diagnostic"]["rq2_row_partition"], {"missing_source_alternative": 3})

    def test_no_rescue_from_extra_takes(self):
        tables = make_tables()
        tables[primary.AUDIO_META].append(source(2, C))
        report = audit.summarize(tables)
        self.assertEqual(report["original_consistency_survivors"], 0)
        self.assertEqual(report["extra_conditional_matches_never_promoted"], 1)
        tables[primary.AUDIO_META].append(source(3, A))
        report = audit.summarize(tables)
        self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 0)
        self.assertEqual(report["conditional_diagnostic"]["rq1_row_partition"], {"multiple_takes_same_alternative": 3})

    def test_known_unmarked_and_missing_column(self):
        tables = make_tables(cues=(A, ""))
        report = audit.summarize(tables)
        self.assertEqual(report["original_consistency_survivors"], 1)
        del tables[primary.RQ1][0]["emoji2"]
        report = audit.summarize(tables)
        self.assertEqual(report["original_consistency_survivors"], 0)
        self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 0)

    def test_direct_audibility_required_for_every_affirmative(self):
        for state, reason in (
            ("no", "conflicting_audibility"),
            ("", "insufficient_corroborated_joint_agreement"),
        ):
            tables = make_tables()
            tables[primary.RQ1][0]["different_sounding"] = state
            report = audit.summarize(tables)
            self.assertEqual(report["original_contrast_subset"]["threshold_partition"], {reason: 1})

    def test_pass_retained_identical_alternatives_never_claimed(self):
        tables = make_tables()
        tables[primary.RQ2][2].update(is_pass="1", emoji1=B)
        report = audit.summarize(tables)
        self.assertEqual(report["fields"]["rq2_alternatives_by_pass"]["yes_same"], 1)
        self.assertEqual(report["original_consistency_survivors"], 0)
        self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 0)

    def test_unresolved_key_cannot_discard_fourth_listener(self):
        tables = make_tables(4)
        for key in (primary.RQ1, primary.RQ2):
            tables[key][-1].update(emoji2=A)
        report = audit.summarize(tables)
        self.assertEqual(report["original_consistency_survivors"], 0)
        self.assertEqual(
            report["conditional_diagnostic"]["threshold_partition"],
            {"unresolved_assignment_block": 1},
        )

    def test_unknown_listener_and_conflicts(self):
        for key, replacement in (("listener_id", ""), ("is_correct", "0")):
            tables = make_tables()
            vote = copy.deepcopy(tables[primary.RQ2][0])
            vote[key] = replacement
            tables[primary.RQ2].append(vote)
            report = audit.summarize(tables)
            self.assertEqual(report["original_consistency_survivors"], 0)
            self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 0)

    def test_multiple_scripts_and_unknown_emoji_are_not_guessed(self):
        for key, replacement in (("transcription", "never_export_other"), ("emoji", "opaque")):
            tables = make_tables()
            tables[primary.AUDIO_META][0][key] = replacement
            report = audit.summarize(tables)
            self.assertEqual(report["original_consistency_survivors"], 0)
            self.assertEqual(report["conditional_diagnostic"]["consistent_pairs"], 0)
