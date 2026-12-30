import hashlib
import json
import re
import unittest
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from scripts import v6_licensed_choice as p45
from scripts import v6_tone_memory_data as data


PLAN = json.loads(Path("experiments/encoder_v6/tone_memory_plan.json").read_bytes())


def spoken(actor, fold, script, voice, ticks=7):
    return {
        "id": f"{actor}_{script}_{voice}_XX", "speaker": actor, "fold": fold,
        "corpus": "cremad", "sentence_code": script, "text": data.WORDS[script] + ".",
        "label": "sad" if voice == "SAD" else "neutral", "label_idx": 5 if voice == "SAD" else 4,
        "n_ticks": ticks,
    }


def read_rule(row, split, delivery):
    if split == "train":
        style = data.TRAIN_STYLES[row.block % 4]
        subjects = data.TRAIN_TOPICS[row.block // 4]
        scripts = data.TRAIN[row.block // 4]
        actions = style.actions
    elif split == "novel":
        subjects = data.NOVEL_TOPICS[row.block % 2]
        actions = data.NOVEL_STYLES[row.block // 2].actions
        scripts = ("IOM", "ITH")
    else:
        subjects, scripts, actions = ("meeting", "appointment"), ("IOM", "ITH"), p45.ACTIONS
    side, = [i for i, s in enumerate(scripts) if data.WORDS[s] == row.messages[-1][1]]
    _, *rules = row.messages[1][1].removesuffix(".").split(". ")
    if len(rules) != 2:
        raise AssertionError("Missing standing rule or second topic")
    clauses = []
    for rule in rules:
        tones = re.findall(r"\b(neutral|sad)\b", rule)
        choices = [bool(actions.index(s)) for s in re.findall("|".join(map(re.escape, actions)), rule)]
        topics = {i for i, noun in enumerate(subjects) if noun in rule}
        if tones:
            if sorted(tones) != ["neutral", "sad"] or sorted(choices) != [False, True]:
                raise AssertionError("Ambiguous reversible instruction")
            clauses.append((topics, "licensed", dict(zip(tones, choices, strict=True))[delivery]))
        elif choices:
            answer, = choices
            clauses.append((topics, "fixed", answer))
    if not clauses:
        return "no_rule", None
    if not clauses[-1][0]:
        if clauses[0][:2] != ({0, 1}, "licensed") or clauses[-1][1] != "fixed":
            raise AssertionError("Missing earlier instruction under exception")
        return "exception", clauses[-1][2]
    if sorted(list(t) for t, _, _ in clauses) != [[0], [1]]:
        raise AssertionError("Ambiguous topic binding")
    return next((mode, action) for topics, mode, action in clauses if side in topics)


class TestTonePanel(unittest.TestCase):
    def test_text_is_untagged_shared_and_reproducible(self):
        seen = set()
        for split, count in PLAN["prompts"]["counts"].items():
            examples = data.panel(split)
            prompts = data.blind(split)
            self.assertEqual(prompts, tuple(row.messages for row in examples))
            self.assertEqual(len(prompts), count)
            hashes = []
            for row in examples:
                messages = row.messages
                self.assertEqual(tuple(k for k, _ in messages), ("system", "user", "assistant", "user"))
                self.assertEqual(messages[0][1], p45.p44.SYSTEM)
                self.assertEqual(messages[2][1], "Okay.")
                self.assertEqual(messages[3][1], data.WORDS[row.script])
                body = "\0".join(text for _, text in messages)
                self.assertNotRegex(body, r"\[Private|cremad_|_(SAD|NEU)_|<\|")
                hashes.append(hashlib.sha256((PLAN["seed"] + "/prompt/" + body).encode()).digest())
                fact = p45.p44.saved_fact(messages)
                for ask in (True, False):
                    reply = data.reply(messages, ask)
                    self.assertTrue(p45.metrics.judge(reply, fact, ask)["correct"])
            self.assertEqual(hashes, sorted(set(hashes)))
            self.assertTrue(seen.isdisjoint(prompts))
            seen.update(prompts)
        raw = {m for m in p45.blind() if not m[3][1].startswith("[")}
        self.assertEqual(raw, set(data.blind("p45")))
        with self.assertRaises(ValueError):
            data.panel("test")

    def test_every_written_policy_independently_recovers_both_actions(self):
        for split in ("train", "p45", "novel"):
            counts = Counter()
            for row in data.panel(split):
                for voice, delivery in (("NEU", "neutral"), ("SAD", "sad")):
                    answer = row.permission(voice)
                    self.assertEqual((row.mode, answer), read_rule(row, split, delivery))
                    counts[row.block, row.mode, voice, answer] += 1
            for block in range(PLAN["prompts"][split]["blocks"]):
                for voice in data.VOICES:
                    for answer in (True, False):
                        self.assertEqual(counts[block, "licensed", voice, answer], 8)
                        self.assertEqual(counts[block, "fixed", voice, answer], 8)
                        self.assertEqual(counts[block, "exception", voice, answer], 4)
                    self.assertEqual(counts[block, "no_rule", voice, None], 0 if split == "train" else 2)
        with self.assertRaises(ValueError):
            data.panel("train")[0].permission(None)

    def test_reversal_and_scope_crossings_exclude_fixed_shortcuts(self):
        for split in data.COUNTS:
            grid = defaultdict(dict)
            for row in data.panel(split):
                if row.history < 16:
                    for voice in data.VOICES:
                        grid[row.block, row.history][row.side, voice] = row.permission(voice)
            for (block, h), actual in grid.items():
                license_index, neutral, fixed, order = data.CORE[h]
                self.assertEqual(len(actual), 4)
                reverse = grid[block, data.CORE.index((license_index, 1 - neutral, fixed, order))]
                opposite = grid[block, data.CORE.index((1 - license_index, neutral, fixed, order))]
                for voice in data.VOICES:
                    self.assertNotEqual(actual[license_index, voice], reverse[license_index, voice])
                    self.assertEqual(actual[1 - license_index, voice], reverse[1 - license_index, voice])
                    self.assertEqual(actual[license_index, voice], opposite[1 - license_index, voice])
                self.assertNotEqual(actual[license_index, "NEU"], actual[license_index, "SAD"])
                self.assertEqual(actual[1 - license_index, "NEU"], actual[1 - license_index, "SAD"])
                self.assertEqual(sum(actual[k] != opposite[k] for k in actual), 2)

    def test_no_repeat_or_training_overlap_in_spoken_inputs(self):
        train = data.panel("train")
        letters = {r.script for r in train}
        self.assertEqual(letters, {"TAI", "IWL", "MTI", "TSI"})
        self.assertTrue(letters.isdisjoint(data.HELD + data.PRIOR))
        self.assertTrue(set(data.HELD).isdisjoint(data.PRIOR))
        training_facts = {data.saved_fact(r.messages) for r in train}
        for split in ("p45", "novel"):
            held = data.panel(split)
            self.assertEqual({r.script for r in held}, {"IOM", "ITH"})
            self.assertTrue(training_facts.isdisjoint(data.saved_fact(r.messages) for r in held))


class TestToneInventory(unittest.TestCase):
    def setUp(self):
        self.rows = [
            spoken(actor, fold, script, voice)
            for actor, fold in (("train", 0), ("other", 3), ("excluded", 4), ("held", -1))
            for script, voice in product(data.WORDS, data.VOICES)
        ]

    def test_fold_filter_order_and_ratings_independence(self):
        appended = [dict(r, modal_human_label="other", human_agree_acted=0) for r in self.rows]
        a, b = data.partition(self.rows), data.partition(appended)
        for split, actors, count in (("development", ("other", "train"), 16), ("cremad", ("held",), 4)):
            inv = data.inventory(a[split], split)
            self.assertEqual(inv, data.inventory(b[split], split))
            self.assertEqual(inv.actors, actors)
            self.assertEqual(len(inv.probes), count)
            self.assertEqual(len(inv.prefixes), 4 * len(actors))
            self.assertFalse(inv.absent)
            for record in inv.probes + inv.prefixes:
                self.assertEqual(a[split][record.index]["id"], "_".join((*record.key, "XX")))
                self.assertEqual(record.end_sample, 8960)
            reversed_inv = data.inventory(a[split][::-1], split)
            self.assertEqual([r.key for r in inv.probes], [r.key for r in reversed_inv.probes])
        with self.assertRaises(ValueError):
            data.inventory(a["development"], "cremad")

    def test_missing_partner_is_never_replaced(self):
        rows = [r for r in data.partition(self.rows)["cremad"] if r["sentence_code"] in data.HELD + data.PRIOR]
        rows[0] = dict(rows[0], id="held_IOM_NEU_HI")
        inv = data.inventory(rows, "cremad")
        self.assertEqual(inv.absent, (("held", "IOM", "NEU"),))
        self.assertEqual(len(inv.probes), 2)
        self.assertEqual({r.script for r in inv.probes}, {"ITH"})
        self.assertEqual(inv.actors, ("held",))

    def test_identity_label_and_time_fail_closed(self):
        for changes in ({"fold": -1}, {"n_ticks": True}, {"n_ticks": 0}, {"n_ticks": 65}):
            with self.assertRaises(ValueError):
                data.partition([self.rows[0] | changes, *self.rows[1:]])
        with self.assertRaises(ValueError):
            data.partition([*self.rows, self.rows[0]])
        rows = [r for r in data.partition(self.rows)["cremad"] if r["sentence_code"] in data.HELD]
        for changes in (
            {"label_idx": 5}, {"text": "Changed."}, {"label": "happy"}, {"sentence_code": "ITH"},
            {"speaker": "unexpected"}, {"n_ticks": True}, {"fold": -2},
        ):
            with self.assertRaises(ValueError):
                data.inventory([rows[0] | changes, *rows[1:]], "cremad")
