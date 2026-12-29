import copy
import unittest

import numpy as np

from scripts import v6_tone_stop_replay as module


def fixture():
    shape = (12, 5, 192)
    ids = np.full(shape, 15, np.int64)
    ids[1, :, 0] = 4
    ids[1, :, 1] = 248046
    ids[1, :, 2:] = -1
    valid = ids != -1
    fields = {
        "hidden": np.stack((valid, valid), axis=-1).astype(np.float16),
        "generated": ids,
        "stop_id": np.where(valid, 248046, -1),
        "nonstop_id": np.where(valid, 15, -1),
        "stop_logit": np.where(valid, -12, 0).astype(np.float32),
        "nonstop_logit": np.zeros(shape, np.float32),
    }
    fields["nonstop_id"][1, :, 0] = 4
    fields["stop_logit"][1, :, 1] = 2
    fields["stop_logit"][0, :, 7:11] = -4
    fields["stop_logit"][3, 4, 191] = -2
    heads = {
        name: {
            "arm": name,
            "offset": 0 if name == "hidden" else None,
            "bias": 0.0,
            "weight": [] if name == "constant" else [1] if name == "log_position" else [4, 3],
        }
        for name in module.stop.ARMS
    }
    return fields, heads


def decode(tokens):
    return "".join({4: " ", 15: "x.", 16: "\t", 8: "x", 6: "."}[i] for i in tokens)


class ReplayTest(unittest.TestCase):
    def test_only_prior_visible_ids_count(self):
        trace, _ = fixture()
        ids = trace["generated"]
        ids[0, 0, :3] = [4, 16, 15]
        mask = module.nonblank(ids, decode)
        self.assertEqual(mask[0, 0, :4].tolist(), [False, False, False, True])
        self.assertFalse(mask[1].any())
        self.assertFalse(mask[:, :, 0].any())

    def test_visibility_decodes_whole_prefix_not_tokens_in_isolation(self):
        trace, _ = fixture()
        visible = module.nonblank(
            trace["generated"], lambda tok: "x" if len(tok) > 1 and len(tok) % 2 == 0 else " "
        )
        self.assertEqual(visible[0, 0, :6].tolist(), [False, False, True, False, True, False])

    def test_realistic_margins_and_cap_overlaps(self):
        trace, heads = fixture()
        before = copy.deepcopy(trace)
        report = module.evaluate(trace, heads, decode)
        self.assertEqual(report["original"]["all"]["capped"], 55)
        for k, v in before.items():
            np.testing.assert_array_equal(trace[k], v)
        promoted = report["arms"]["hidden"]
        self.assertEqual(promoted["all"]["capped"], 49)
        self.assertEqual(promoted["all"]["intercepts"], 6)
        self.assertEqual(promoted["context"]["intercepts"], 4)
        self.assertEqual(promoted["zero"]["intercepts"], 2)
        self.assertEqual(promoted["all"]["new_stops_at_cap"], 1)
        self.assertEqual(promoted["all"]["new_terminal_punctuation"], 6)
        self.assertEqual(promoted["all"]["saved_steps"], 5 * 183)
        self.assertEqual(promoted["all"]["shortest_intercept"], 8)
        self.assertEqual(promoted["all"]["earlier_than_natural"], 0)
        self.assertEqual(promoted["all"]["eligible_paths"], 6)
        self.assertFalse(report["promote"])

    def test_no_assistance_with_empty_prefix(self):
        trace, heads = fixture()
        report = module.evaluate(trace, heads, lambda x: "   ")
        for row in report["arms"].values():
            self.assertEqual(row["sha256"], report["original"]["sha256"])
            self.assertIsNone(row["all"]["shortest_intercept"])

    def test_nonterminal_intercept_on_a_later_native_stop_is_not_a_recovered_cap(self):
        trace, heads = fixture()
        trace["generated"][0, 0, :8] = 8
        trace["nonstop_id"][0, 0, :8] = 8
        trace["generated"][0, 0, 191] = 248046
        trace["stop_logit"][0, 0, 191] = 1
        row = module.evaluate(trace, heads, decode)["arms"]["hidden"]["all"]
        self.assertEqual(row["new_terminal_punctuation"], 5)
        self.assertEqual(row["earlier_than_natural"], 1)
        self.assertEqual(row["cap_to_stop"], 5)

    def test_immutable_control_fields(self):
        for change in (
            "missing",
            "wrong_name",
            "gap",
            "reordered_stop",
            "oversized",
            "out_of_range",
        ):
            trace, heads = fixture()
            if change == "missing":
                del heads["shuffled"]
            elif change == "wrong_name":
                heads["constant"]["arm"] = "hidden"
            elif change == "gap":
                trace["generated"][0, 0, 2] = -1
            elif change == "reordered_stop":
                trace["stop_id"][1, 0, 1] = 248044
            elif change == "oversized":
                trace["generated"] = np.repeat(trace["generated"], 2, axis=0)
            else:
                trace["generated"][0, 0, 191] = 248320
            with self.subTest(change=change), self.assertRaises(ValueError):
                module.evaluate(trace, heads, decode)

    def test_a_late_token_change_is_not_an_early_stop(self):
        trace, _ = fixture()
        original = trace["generated"]
        changed = original.copy()
        changed[0, 0, 5] = 8
        with self.assertRaises(ValueError):
            module.safety(original, changed)
        changed = original.copy()
        changed[0, 0, 7:] = -1
        changed[0, 0, 7] = 248044
        with self.assertRaises(ValueError):
            module.safety(original, changed)

    def test_late_replacement_must_be_preserved_when_no_native_end(self):
        trace, heads = fixture()
        heads["hidden"]["offset"] = None
        report = module.evaluate(trace, heads, decode)
        for row in report["arms"].values():
            self.assertEqual(row["sha256"], report["original"]["sha256"])
            self.assertEqual(row["all"]["saved_steps"], 0)
