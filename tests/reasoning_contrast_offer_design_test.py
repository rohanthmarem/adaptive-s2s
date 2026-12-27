import functools
import hashlib
import json
import operator
import tempfile
import unittest
from pathlib import Path

from reasoning_contrast_offer import checked, digest, write
from reasoning_contrast_offer_blocks import build, grouping, read_aloud
from reasoning_contrast_offer_design import context, control_cases
from reasoning_contrast_offer_ratings import AUDITORS, PARTITIONS, estimates
from reasoning_contrast_offer_source import card, dialogues


def flight(n, hour, price, prefix):
    text = f"{prefix} {hour}:05 pm and costs \u0024{price}."
    attrs = [
        ("departure", f"{hour}:05 pm", f"{hour + 12}:05"),
        ("fare", f"\u0024{price}", str(price)),
    ]
    values = [
        {
            "slot": role,
            "act": "OFFER",
            "canonical_values": [canonical],
            "values": [value],
        }
        for role, value, canonical in attrs
    ]
    spans = [
        {
            "slot": role,
            "start": text.index(value),
            "exclusive_end": text.index(value) + len(value),
        }
        for role, value, _ in attrs
    ]
    return {
        "speaker": "SYSTEM",
        "utterance": text,
        "frames": [{"actions": values, "service": "Flights_2", "slots": spans}],
    }


def row(n, h, p, label):
    return card(flight(n, h, p, label)) | {
        "dialogue": str(n),
        "index": 1,
        "followup": None,
    }


class OfferDesign(unittest.TestCase):
    def test_stream_pinned_release_across_arbitrary_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.json"
            data = [{"x": "x" * 65520}, {"y": "z\n  },\n"}, {"u": "z" * 72000}]
            raw = json.dumps(data, indent=2).encode()
            path.write_bytes(raw)
            digest_state = hashlib.sha256()
            self.assertEqual(list(dialogues(path, digest_state)), data)
            expected = (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest().encode()
            )
            self.assertEqual(
                digest_state.hexdigest(), hashlib.sha256(expected).hexdigest()
            )

    def test_refuse_new_or_altered_payloads(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "inputs"
            write(p, {"n": 1})
            identity = digest(p)
            write(p, {"n": 1})
            with self.assertRaises(FileExistsError):
                write(p, {"n": 2})
            self.assertEqual(checked(p, identity), p)
            p.write_text("x")
            with self.assertRaises(ValueError):
                checked(p, identity)

    def test_do_not_accept_a_wrong_literal_or_a_multi_value_offer(self):
        turn = flight(1, 3, 71, "It leaves at")
        self.assertIsNotNone(card(turn))
        frame = turn["frames"][0]
        frame["actions"][0]["values"].append("6:05 pm")
        self.assertIsNone(card(turn))
        frame["actions"][0]["values"] = ["5:05 pm"]
        self.assertIsNone(card(turn))

    def test_matched_corners_keep_prior_words(self):
        current = row(0, 3, 21, "It leaves at")
        prior_a = row(1, 7, 21, "Departure is at")
        prior_b = row(2, 3, 45, "There's one at")
        item = build(current, prior_a, prior_b, True)
        self.assertEqual(
            [h["raw"] for h in item["history"]], [prior_a["text"], prior_b["text"]]
        )
        self.assertEqual(grouping([current, prior_a, prior_b])["hold"], [item])
        self.assertIsNone(build(current, prior_a, prior_a, True))
        with self.assertRaises(ValueError):
            build(current, prior_b, prior_a, True)

    def test_edit_only_one_value_and_preserve_named_roles(self):
        current = row(0, 3, 21, "It leaves at")
        donor = row(1, 7, 45, "The bus goes at")
        item = build(current, donor, donor, False)
        a, b = item["history"]
        self.assertEqual(a["raw"], "The bus goes at 7:05 pm and costs $21.")
        self.assertEqual(b["raw"], "The bus goes at 3:05 pm and costs $45.")
        self.assertIn("three oh five p m", b["spoken"])
        self.assertIn("twenty-one dollars", a["spoken"])
        first = context(item, a["raw"], "Mm.")
        second = context(item, b["raw"], "Mm.")
        self.assertEqual(first | {"prior": second["prior"]}, second)
        controls = dict(control_cases("hold", 0, item, "Mm."))
        self.assertEqual(first, controls["undetected_asr"])
        self.assertFalse(controls["flagged_asr"]["reliable"])
        self.assertFalse(controls["side_effect"]["read_only"])

    def test_mismatched_or_ambiguous_readings_stay_literal(self):
        for value, reference in [
            ("12:05", "00:05"),
            ("6pm", "06:00"),
            ("$72", "73"),
            ("20", "20"),
        ]:
            self.assertEqual(
                read_aloud({"value": value, "canonical": reference}), value
            )
        self.assertEqual(
            read_aloud({"value": "12:05 AM", "canonical": "00:05"}),
            "twelve oh five a m",
        )

    def test_hidden_priors_and_auditors_do_not_leak_to_text(self):
        card_a = row(0, 4, 20, "This option arrives at")
        card_b = row(1, 7, 80, "It's at")
        pair = build(card_a, card_b, card_b, False)
        visible = context(pair, pair["history"][0]["raw"], "A reaction.")
        self.assertEqual(
            set(visible),
            {"current", "prior", "reaction", "fields", "reliable", "read_only"},
        )
        ids = list(range(51))
        panels = [ids[span] for _, _, span in PARTITIONS.values()] + [ids[AUDITORS]]
        self.assertEqual(sorted(functools.reduce(operator.iadd, panels, [])), ids)
        fake = [{"a": (i, 99)} for i in range(6)]
        self.assertEqual(estimates(fake, "a", 1)["three"], 4)
        self.assertEqual(estimates(fake, "a", 0)["single"], 0)
