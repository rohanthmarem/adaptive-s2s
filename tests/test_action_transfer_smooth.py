import hashlib
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from action_transfer_smooth import (
    REPO,
    REVISION,
    annotation,
    catalog,
    conversation,
    inspect_clip,
    partition,
    report,
)


def segment(start, end, role, text, turn, channel=0):
    return {
        "start": start,
        "end": end,
        "channelIndex": channel,
        "attributes": {"speaker": role, "turn": turn},
        "text": text,
    }


class Smooth(unittest.TestCase):
    def test_conversation_and_reused_frames_are_grouped_across_clips(self):
        prefix = "edu_02_2ch/1234_a"
        a = prefix + "_seg3_4_active.json"
        b = prefix + "_seg4_5_active.json"
        self.assertEqual(conversation(a), conversation(b))
        self.assertEqual(partition(a), partition(b))
        entries = [
            {"rfilename": name, "blobId": str(i), "size": 20}
            for i, name in enumerate([a, b, a[:-5] + ".wav", b[:-5] + ".wav"])
        ]
        meta = {
            "gated": False,
            "private": False,
            "sha": REVISION,
            "cardData": {"license": "cc-by-nc-4.0"},
            "siblings": entries,
        }
        rows, summary = catalog(meta)
        self.assertFalse(rows)
        self.assertEqual(summary["overlap_excluded"], 2)
        meta["gated"] = True
        with self.assertRaises(ValueError):
            catalog(meta)

    def test_every_request_stays_in_the_metadata_partition(self):
        raw = b'{"instances":[]}'
        item = {
            "rfilename": next(
                f"edu/a{i}_seg1_active.json"
                for i in range(1000)
                if partition(f"edu/a{i}_seg1_active.json") == 0
            ),
            "size": len(raw),
            "blobId": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
        }

        def read(url, cap):
            self.assertIn(REPO, url)
            self.assertIn(REVISION, url)
            self.assertTrue(url.endswith(".json"))
            return raw

        self.assertEqual(annotation(item, read), [])
        with self.assertRaises(ValueError):
            annotation(dict(item, blobId="bad"), read)
        with self.assertRaises(ValueError):
            annotation(dict(item, rfilename="anything.wav"), read)
        path = next(
            f"edu/a{i}_seg1_active.json" for i in range(50) if partition(f"edu/a{i}_seg1_active.json") != 0
        )
        with self.assertRaises(ValueError):
            annotation(dict(item, rfilename=path), read)

    def test_complete_incomplete_and_feedback_are_separate(self):
        rows = [
            segment(0.48, 0.7, "A", "嗯。", "complete"),
            segment(1.2, 1.42, "A", "嗯", "incomplete"),
            segment(2.1, 2.31, "A", "嗯", "backchannel"),
            segment(2.9, 3.2, "B", "呢", "complete", 1),
            segment(5.0, 5.2, "A", "尾", "complete"),
        ]
        counts = Counter()
        cases = inspect_clip("a/file", rows, counts, False)
        result = report(cases)
        self.assertEqual(result["complete_incomplete"]["pairs"], 1)
        self.assertEqual(result["complete_backchannel"]["pairs"], 1)
        self.assertEqual(counts["right_censored"], 1)
        self.assertEqual(result["classes"]["complete"], 2)
        self.assertNotIn("嗯", str(result))

    def test_overlap_and_unknown_timings_never_create_clean_mixed_examples(self):
        rows = [
            segment(0.5, 0.7, "A", "嗯", "complete"),
            segment(0.6, 1.1, "unknown", "<pause>", None, 1),
            segment(3, 4, "A", "尾", "complete"),
        ]
        self.assertFalse(inspect_clip("a/file", rows, Counter(), False))
        self.assertEqual(len(inspect_clip("a/file", rows, Counter(), True)), 1)
        rows[0]["end"] = 0.2
        with self.assertRaises(ValueError):
            inspect_clip("a/file", rows, Counter(), True)
