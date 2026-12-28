import contextlib
import copy
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import policy_prosody as audit


A = "\U0001f600"
B = "\U0001f640"


def clip(key, cue):
    return {
        "file_name": f"private_dir/private_clip_{key}.wav",
        "speaker_id": "private_reader",
        "utterance_id": "private_script",
        "transcription": "private_words " + cue,
        "emoji": cue,
        "ex1_intent": "private_intent",
        "ex2_interpretation": "private_interpretation",
    }


def fixture(n=3):
    first, second = [], []
    for i in range(n):
        identity = {
            "speaker_id": "private_reader",
            "utterance_id": "private_script",
            "listener_id": f"private_listener_{i}",
            "two_emojis": "True",
        }
        first.append(dict(identity, target="1"))
        second.append(dict(identity, similar_sounding="no", is_correct="1", is_pass="0"))
    return {
        audit.AUDIO_META: [clip(0, A), clip(1, B)],
        audit.READERS: [{"speaker_id": "private_reader", "mic": "private_mic"}],
        audit.LISTENERS: [{"listener_id": r["listener_id"], "age": "private_age"} for r in first],
        audit.RQ1: first,
        audit.RQ2: second,
    }


def report(tables):
    return audit.census(tables, {})


class TestProsodyCensus(unittest.TestCase):
    def test_protocol_pinned_and_no_unlisted_files(self):
        self.assertEqual(len(audit.registration()), 64)
        with patch("urllib.request.urlopen") as network:
            with self.assertRaises(audit.AuditFailure):
                audit.download("wav_files/forbidden.wav")
            network.assert_not_called()
        with self.assertRaises(audit.AuditFailure):
            audit.check_file("README.md", b"license: other")

    def test_pinned_archive_replay_and_no_overwrite(self):
        fake = {
            "README.md": b"license: cc-by-4.0",
            "analysis/scripts/rq1.R": b"RQ1_data.csv",
            "analysis/scripts/rq2.R": b"RQ2_data.csv",
        }
        for name, rows in fixture().items():
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            fake[name] = stream.getvalue().encode()
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(audit, "CACHE", Path(root)),
            patch.object(audit, "check_cache"),
            patch.object(audit, "download", side_effect=fake.__getitem__) as download,
            patch.object(audit, "RESULT", Path(root) / "report.json"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            audit.fetch()
            with patch("sys.argv", ["census", "audit"]):
                audit.main()
            audit.fetch()
            self.assertEqual(download.call_count, len(audit.FILES))
            sealed = audit.RESULT.read_bytes()
            self.assertNotIn(b"private_", sealed)
            with patch("sys.argv", ["census", "verify"]):
                audit.main()
            path = audit.CACHE / audit.RQ1
            path.write_bytes(path.read_bytes() + b"\n")
            for command in ("fetch", "audit", "verify"):
                with patch("sys.argv", ["census", command]), self.assertRaises(audit.AuditFailure):
                    audit.main()
            self.assertEqual(audit.RESULT.read_bytes(), sealed)

    def test_parse_counts_malformed_and_duplicates(self):
        rows, stats = audit.parse_csv('utterance_id,target\nx,1\nx,1\nbad\n')
        self.assertEqual(len(rows), 2)
        self.assertEqual(stats["rows"], 3)
        self.assertEqual(stats["duplicate_rows"], 1)
        self.assertEqual(stats["malformed_rows"], 1)
        with self.assertRaises(audit.AuditFailure):
            audit.parse_csv("utterance_id,utterance_id\n0,1\n")
        with self.assertRaises(audit.AuditFailure):
            audit.parse_csv("private_id,private_secret\n0,1\n")

    def test_independent_votes_and_no_row_material(self):
        t = fixture()
        t[audit.RQ2][-1].update(is_pass="1", is_correct="0")
        result = report(t)
        self.assertEqual(result["status"], "supported_subset")
        self.assertEqual(result["linkage"]["strong_pairs"], 1)
        self.assertEqual(result["rq2"]["vote_partition"]["pass_subtype_unresolved"], 1)
        self.assertNotIn(b"private_", audit.encoded(result))
        for rows in t.values():
            rows.reverse()
        self.assertEqual(report(t), result)

    def test_difference_and_identification_by_same_listener(self):
        t = fixture()
        t[audit.RQ2][0]["is_correct"] = "0"
        t[audit.RQ2][1]["similar_sounding"] = "yes"
        self.assertEqual(report(t)["linkage"]["pair_partition"], {"insufficient_joint_agreement": 1})
        t[audit.RQ2][2]["is_pass"] = "yes"
        self.assertEqual(report(t)["linkage"]["pair_partition"], {"contradictory_vote_flags": 1})

    def test_pass_skip_tie_and_unresolved_votes_remain_in_denominator(self):
        for change in ({"is_tie": "1"}, {"skip": "true"}, {"is_correct": ""}, {"is_pass": ""}):
            with self.subTest(change=change):
                t = fixture(4)
                for row in t[audit.RQ2][:2]:
                    row.update(change)
                stats = report(t)
                self.assertEqual(stats["linkage"]["strong_pairs"], 0)
                self.assertEqual(sum(stats["rq2"]["vote_partition"].values()), 4)

    def test_no_extrapolation_from_utterance_or_filename(self):
        t = fixture()
        for row in t[audit.AUDIO_META]:
            row.pop("speaker_id")
            row["file_name"] = "private_reader/" + row["file_name"]
        result = report(t)
        self.assertEqual(result["status"], "no_verified_links")
        self.assertIsNone(result["total_strong_pairs_in_release"])
        self.assertEqual(result["linkage"]["rq2_row_partition"], {"no_recording_reader_utterance_keys": 3})
        self.assertEqual(result["recordings"]["wordings_with_distinct_marked_cues"], 1)

    def test_unknown_with_nonunique_recording_set(self):
        t = fixture()
        t[audit.AUDIO_META].append(clip(2, B))
        self.assertEqual(report(t)["linkage"]["rq2_row_partition"], {"multiple_candidate_pairs": 3})
        for row in t[audit.RQ1] + t[audit.RQ2]:
            row.update(file_1="private_clip_0.wav", file_2="private_clip_1.wav")
        self.assertEqual(report(t)["linkage"]["strong_pairs"], 1)
        t[audit.AUDIO_META][0]["speaker_id"] = "private_other"
        self.assertEqual(report(t)["linkage"]["rq2_row_partition"], {"reader_conflict": 3})

    def test_unmarked_requires_confirmed_contrast(self):
        t = fixture()
        t[audit.AUDIO_META][1] = clip(1, "")
        self.assertEqual(report(t)["status"], "no_verified_links")
        for row in t[audit.RQ1] + t[audit.RQ2]:
            row["two_emojis"] = "False"
        self.assertEqual(report(t)["linkage"]["strong_contrast"], {"no": 1})
        t[audit.AUDIO_META][1].pop("emoji")
        self.assertEqual(report(t)["status"], "no_verified_links")

    def test_no_word_or_recording_or_cue_mismatch(self):
        for key in ("transcription", "file_name", "emoji"):
            with self.subTest(key=key):
                t = fixture()
                t[audit.AUDIO_META][1][key] = (
                    "private_other" if key == "transcription" else t[audit.AUDIO_META][0][key]
                )
                self.assertEqual(report(t)["status"], "no_verified_links")

    def test_explicit_pair_key(self):
        t = fixture()
        for row in t[audit.RQ1] + t[audit.RQ2] + t[audit.AUDIO_META]:
            row.pop("utterance_id")
            row["pair_id"] = "private_pair"
        self.assertEqual(report(t)["linkage"]["strong_pairs"], 1)
        t[audit.AUDIO_META].append(dict(clip(2, ""), pair_id="private_pair"))
        self.assertEqual(report(t)["status"], "no_verified_links")

    def test_quarantine_conflicting_duplicates_and_missing_listeners(self):
        t = fixture(2)
        t[audit.RQ2].append(copy.copy(t[audit.RQ2][0]))
        self.assertEqual(report(t)["linkage"]["pair_partition"], {"insufficient_listeners": 1})
        t[audit.RQ2][-1]["is_correct"] = "0"
        self.assertEqual(report(t)["linkage"]["pair_partition"], {"conflicting_duplicate_votes": 1})
        t = fixture()
        t[audit.RQ1].pop()
        self.assertEqual(report(t)["linkage"]["pair_partition"], {"listener_membership_mismatch": 1})

    def test_identity_and_linkage_are_separate(self):
        t = fixture()
        t[audit.RQ2][1].pop("listener_id")
        t[audit.RQ2][2]["two_emojis"] = ""
        result = report(t)
        self.assertEqual(result["linkage"]["rq2_row_partition"], {
            "linked": 1, "missing_listener": 1, "unknown_contrast": 1,
        })
        self.assertEqual(result["linkage"]["strong_pairs"], 0)
        self.assertEqual(result["rq2"]["row_only_upper_bound_pairs"], 1)
        self.assertIsNone(result["total_strong_pairs_in_release"])

    def test_unmatched_file_reference_never_falls_back_to_block(self):
        t = fixture()
        for row in t[audit.RQ2]:
            row["file_1"] = "unknown_clip"
            row["file_2"] = "private_clip_1.wav"
        result = report(t)
        self.assertEqual(result["linkage"]["rq2_row_partition"], {"unresolved_recording_refs": 3})
        self.assertEqual(result["linkage"]["pair_partition"], {"rq1_only": 1})

    def test_missing_listener_cannot_disappear_from_a_qualifying_pair(self):
        t = fixture(4)
        t[audit.RQ1][-1].pop("listener_id")
        t[audit.RQ2][-1].pop("listener_id")
        linkage = report(t)["linkage"]
        self.assertEqual(linkage["pair_partition"], {"incomplete_listener_denominator": 1})
        self.assertEqual(linkage["strong_pairs"], 0)

    def test_disjoint_references_with_different_roles(self):
        t = fixture()
        for row in t[audit.RQ1] + t[audit.RQ2]:
            row["file_name_1"] = "private_clip_0.wav"
            row["file_name_2"] = "private_clip_1.wav"
        for row in t[audit.AUDIO_META]:
            row.pop("speaker_id")
        for row in t[audit.RQ2]:
            row["speaker_id"] = "private_other"
        linkage = report(t)["linkage"]
        self.assertEqual(linkage["strong_pairs"], 0)
        self.assertEqual(linkage["pair_partition"], {"rq1_only": 1, "rq2_only": 1})

    def test_malformed_source_prevents_confirmed_evidence(self):
        result = audit.census(fixture(), {audit.RQ1: {"malformed_rows": 1}})
        self.assertEqual(result["linkage"]["pair_partition"], {"malformed_source_rows": 1})


if __name__ == "__main__":
    unittest.main()
