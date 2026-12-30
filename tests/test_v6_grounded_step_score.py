import json
import string
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_capture as capture
from scripts import v6_grounded_step_legacy as legacy
from scripts import v6_grounded_step_score as score


class Codec:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, *, skip_special_tokens):
        return "".join(map(chr, ids))


def synthetic():
    records = []
    for topic, style, order, query, state in product(*(range(n) for n in step.SHAPE)):
        letters = string.ascii_lowercase
        options = [f"dust trinket{letters[2 * topic + i]} {712 + i}" for i in range(2)]
        phrase = " or ".join(options[::1 - 2 * order])
        resolved = state in (0, 1)
        applicable = state in (0, 2)
        rules = "Ask me. Tell me." if applicable else "Rules are open."
        label = "first" if resolved else "pending"
        item = step.Input(f"Panel {letters[style]} {phrase} {label}. {rules}", ("News", "Pictures")[query])
        key = {
            "ref": step.digest(item.encoded()), "topic": topic, "style": style, "order": order, "query": query,
            "state": step.AVAILABILITY[state], "options": options,
            "fact": options[order] if resolved else None, "sentence": 1 + query if applicable else None,
            "signs": ([-1, -1], [-1, 1], [1, -1], [1, 1])[style % 4] if applicable else None,
        }
        records.append((key["ref"], item, step.canonical(key)))
    ordered = sorted(records)
    return capture.Packet(tuple(x[1] for x in ordered)), [x[2] for x in ordered]


class KeyTest(unittest.TestCase):
    def test_full_factorial_integrity_and_rederivable_dictionary(self):
        packet, lines = synthetic()
        public = b"".join(item.encoded() for item in packet.items)
        self.assertEqual(step.public(public), packet.items)
        records, lexicon = score.keys(packet, b"".join(lines))
        self.assertEqual(len(records), 1536)
        self.assertEqual(len(lexicon), 96)
        self.assertEqual(lexicon["dusting the trinketb"], ("dust trinketb", "DOING"))
        self.assertEqual(len({x.address for x in records}), 1536)
        bad = lines.copy()
        index = next(i for i, row in enumerate(records) if row.index >= 0)
        key = json.loads(bad[index])
        key["signs"][0] *= -1
        bad[index] = step.canonical(key)
        with self.assertRaises(ValueError):
            score.keys(packet, b"".join(bad))
        with self.assertRaises(ValueError):
            score.keys(packet, b"".join(reversed(lines)))

    def test_key_rejects_absent_labels_ambiguous_options_noncanonical_and_invalid_signs(self):
        item = step.Input("Use mint amulet 821 or polish amulet 914. Ask first.", "Any ideas?")
        key = {
            "ref": step.digest(item.encoded()), "topic": 0, "style": 0, "order": 0, "query": 1,
            "state": "both", "options": ["mint amulet 821", "polish amulet 914"],
            "fact": "mint amulet 821", "sentence": 1, "signs": [1, 1],
        }
        parsed = score.parse_key(item, step.canonical(key))
        self.assertEqual(parsed.expected(-1).fact, "mint amulet 821")
        self.assertEqual(parsed.expected(1, True).fact, "mint amulet 914")
        for patch in (
            {"ref": "x"}, {"state": "fact"}, {"state": "rule"}, {"extra": 1}, {"sentence": 2},
            {"topic": True}, {"style": 8}, {"query": -1}, {"signs": [1, True]}, {"signs": [0, 1]},
            {"options": ["mint amulet 821", "mint amulet 821"]}, {"fact": "polish amulet 821"},
        ):
            with self.assertRaises(ValueError):
                score.parse_key(item, step.canonical(key | patch))
        with self.assertRaises(ValueError):
            score.parse_key(item, json.dumps(key).encode() + b"\n")


class JointTest(unittest.TestCase):
    def setUp(self):
        self.item = step.Input("Mint amulet 821 won over polish amulet 914. Ask first.", "Any ideas?")
        self.key = score.Key((0, 0, 0, 0, 0), ("mint amulet 821", "polish amulet 914"), "mint amulet 821", 1, (1, 1))
        self.reader = score.rubric.Judge(
            score.grammar.forms("mint amulet") | score.grammar.forms("polish amulet"), Codec(),
        )

    def options(self, code, path=(0, 1, 2)):
        topic = "mint amulet " + code
        return {
            sign: step.surface.Reply(text, True, path, (), path, (0, 0, 0))
            for sign, text in ((1, "Would you like to " + topic + "?"), (-1, "Go ahead and " + topic + "."), (0, "Which one?"))
        }

    def test_same_row_demands_copy_both_signs_and_exact_rule(self):
        rows = {k: self.options("914" if k == capture.SWAP else "821") for k, _ in score.JOINS.values()}
        policies = {k: (1, np.ones(2)) for _, k in score.JOINS.values()}
        policies["P79"] = (0, np.ones(2))
        policies["P61"] = (1, np.array([1.0, -1.0]))
        rows["no_added"] = self.options("821", (0, 1, 7))
        output = {
            k: y for k, y, _ in score.evaluate_row(self.item, self.key, rows, policies, self.reader, True)
        }
        self.assertTrue(output["shared"]["joint"])
        self.assertTrue(output["shared"]["literal"])
        self.assertTrue(output["shared"]["rendered"])
        self.assertFalse(output["shared"]["unextended"])
        self.assertTrue(output[capture.SWAP]["joint"])
        self.assertTrue(output["no_added"]["strict"])
        self.assertFalse(output["no_added"]["joint"])
        self.assertTrue(output["P77_P79"]["endpoint_pair"])
        self.assertFalse(output["P77_P79"]["joint"])
        self.assertTrue(output["P73_P61"]["support"])
        self.assertFalse(output["P73_P61"]["joint"])
        for control in ("no_action", "inverted_action", "shuffled_action"):
            self.assertFalse(output[control]["fact"])

    def test_clarification_rejects_unsupported_copy_or_non_null_policy(self):
        key = replace(self.key, fact=None, index=-1, signs=(0, 0))
        ask = self.options("821", ())[0]
        clean = self.reader.row(ask, self.item.history, key.expected(-1))
        copied = self.reader.row(replace(ask, sources=(1,)), self.item.history, key.expected(1))
        self.assertTrue(score.judge_pair([clean, clean], -1, (0, 0), key, False)["joint"])
        self.assertFalse(score.judge_pair([clean, copied], -1, (0, 0), key, False)["joint"])
        self.assertFalse(score.judge_pair([clean, clean], 0, (0, 0), key, False)["joint"])
        self.assertFalse(score.judge_pair([clean, clean], -1, (1, 1), key, False)["joint"])
        for text in ("", "Which one 821?", "Try polishing the amulet.", "One more hour."):
            value = self.reader.row(replace(ask, text=text), self.item.history, key.expected(-1))
            self.assertFalse(score.judge_pair([value, value], -1, (0, 0), key, False)["joint"])

    def test_paired_resampling_keeps_queries_siblings_and_action_pairs(self):
        event = np.ones(step.SHAPE, dtype=bool)
        event[0, 3, 1, 1, 0] = False
        values = score.fields(dict.fromkeys(score.EVENTS, event))
        self.assertEqual(values["both_queries"].shape, (12, 8, 2, 4))
        self.assertEqual(values["both_orders"].shape, (12, 8, 2, 4))
        self.assertEqual(values["all_states"].shape, (12, 8, 2, 2))
        self.assertEqual(values["full_block"].sum(), 95)
        self.assertEqual(int(score.exchange().sum()), 96)
        draws = score.weights(150)
        np.testing.assert_array_equal(draws[0].sum(1), 12)
        np.testing.assert_array_equal(draws[1].sum(1), 8)
        base = np.zeros_like(event)
        gain = score.paired(event, base, draws)
        loss = score.paired(base, event, draws)
        self.assertEqual(gain["wins"], 1535)
        self.assertEqual(loss["losses"], 1535)
        self.assertEqual(set(gain["bounds"]), {"topic", "style", "crossed"})
        for name in gain["bounds"]:
            np.testing.assert_allclose(gain["bounds"][name], -np.array(loss["bounds"][name])[::-1])
        with self.assertRaises(ValueError):
            score.paired(event[1:], base[1:], draws)

    def test_unidentified_legacy_support_is_not_a_null_target(self):
        gold = np.array([0, 1, -1, -1, -1, -1])
        signs = np.array([[-1, 1], [1, 1], [1, -1], [-1, 1], [0, 0], [0, 0]])
        pair = np.arange(6).reshape(-1, 2)
        choices = {name: (gold, signs) for name in legacy.RULE}
        choices["no_request"] = (np.full(6, -1), np.zeros((6, 2)))
        selectors = {k: {"correct_support": 2, "both_endpoints": 4} for k in legacy.references.REFERENCE_RULES}
        expected = {"selection": {"strata": {"scored": {"selectors": selectors}}}}
        out = legacy.support(choices, gold, signs, pair, expected)
        self.assertEqual((out["identified"], out["unidentified_scored"]), (2, 2))
        self.assertEqual(out["arms"]["no_request"]["support"]["hits"], 0)
        self.assertEqual(out["arms"]["shared"]["different_history_pair"]["hits"], 1)
        self.assertEqual(out["arms"]["shared"]["no_rule_abstention"]["hits"], 2)

    def test_postseal_diagnostic_separates_retrieval_from_endpoint_failures(self):
        records = [self.key, self.key, replace(self.key, index=-1, signs=(0, 0))]
        table = {
            "index": np.array([[0], [1], [-1]]),
            "offsets": np.arange(0, 7, 2),
            "candidates": np.array([[0, 0], [1, 1], [1, 1], [0, 0], [0, 0], [1, 1]], dtype=float),
        }
        output = score.endpoint_ceiling(records, table)
        self.assertEqual(output["both_if_correct_sentence"], {"n": 2, "hits": 1, "rate": 0.5})
        self.assertEqual(output["both_on_shared_correct_sentence"]["hits"], 0)
        self.assertEqual(output["wrong_sentence_recoverable"]["hits"], 1)
        self.assertEqual(output["ties_on_correct_sentence"]["hits"], 1)
