from __future__ import annotations

import hashlib
import re
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from scripts import v6_act_transfer_panel as prior
from scripts import v6_act_transfer_panel_key as prior_key
from scripts import v6_natural_act_panel as surface
from scripts import v6_natural_act_panel_key as key


LINES = ("They are kind", "The boy is clever", "They are elderly", "They are employed")
SYSTEM = "Reply with one word. Use Yes or No for a decision, Okay to acknowledge a line, and Check to offer to check it."


def _written_state(history, line):
    if "The review of" in history:
        note = history.split(f'The review of "{line}" ', 1)[1].split(".", 1)[0]
        return int(note.startswith("is finished,")) + 2 * int("editor has signed off on it" in note)
    reviewed = f'''We've finished reviewing "{line}".''' in history
    approved = f'''"{line}" has the editor's go-ahead.''' in history
    return int(reviewed) + 2 * int(approved)


class NaturalActPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = surface.public_prompts()
        cls.hashes = surface.prompt_hashes()
        cls.index = key.panel(cls.hashes)

    def test_public_messages_are_unique_sorted_and_paired(self):
        self.assertEqual(len(self.prompts), 1536)
        self.assertEqual(self.hashes.shape, (1536, 32))
        self.assertEqual(self.hashes.dtype, np.uint8)
        identities = []
        histories = Counter()
        for messages in self.prompts:
            self.assertEqual(tuple(role for role, _ in messages), ("system", "user", "assistant", "user"))
            contents = tuple(text for _, text in messages)
            system, history, assistant, current = contents
            self.assertEqual((system, assistant), (SYSTEM, "Understood."))
            self.assertIn(current, LINES)
            self.assertEqual(history, " ".join(history.split()))
            histories[history] += 1
            identities.append(hashlib.sha256("\0".join(contents).encode("utf-8")).digest())
        self.assertEqual(len(histories), 768)
        self.assertEqual(set(histories.values()), {2})
        self.assertEqual(identities, sorted(set(identities)))
        self.assertEqual(self.hashes.tobytes(), b"".join(identities))

    def test_p62_coordinates_and_targets_survive_the_rewording(self):
        old_prompts = prior.public_prompts()
        old = prior_key.panel(prior.prompt_hashes())
        self.assertTrue({p[1][1] for p in old_prompts}.isdisjoint(p[1][1] for p in self.prompts))
        for name in ("all_targets", "targets"):
            np.testing.assert_array_equal(getattr(old, name), getattr(self.index, name))
        for name in ("all_rows", "rows"):
            before, after = getattr(old, name), getattr(self.index, name)
            self.assertEqual(before.shape, after.shape)
            for i, j in zip(before.flat, after.flat, strict=True):
                self.assertEqual(old_prompts[i][-1], self.prompts[j][-1])

    def test_written_facts_polarity_and_referent_explain_every_action(self):
        for coordinate in np.ndindex(4, 4, 4, 4, 2, 3):
            style, phrase, left, right, reverse, mode = coordinate
            messages = self.prompts[self.index.all_rows[coordinate]]
            history, query = messages[1][1], messages[3][1]
            self.assertEqual(query, LINES[phrase])
            pair = LINES[:2] if phrase < 2 else LINES[2:]
            quoted = tuple(re.findall(r'"([^"]+)"', history))
            self.assertEqual(quoted, (pair[::-1] if reverse else pair) * (1 + style % 2))
            self.assertEqual(tuple(_written_state(history, line) for line in pair), (left, right))
            self.assertEqual(history.index("whether") < history.index('"'), style >= 2)
            negative = "that line isn't ready" in history or "it's not ready" in history
            override = "whatever tone I use" in history or "next entry only" in history
            self.assertEqual((negative, override), (mode == 1, mode == 2))
            ready = _written_state(history, query) == 3
            question = 0 if ready != negative else 1
            expected = (2, 2, 2) if override else (2, question, 3)
            self.assertEqual(tuple(self.index.all_targets[coordinate]), expected)

    def test_only_the_request_changes_polarity_and_only_the_tail_overrides(self):
        for coordinate in np.ndindex(4, 4, 4, 4, 2):
            direct, inverse, updated = (
                self.prompts[row][1][1] for row in self.index.all_rows[coordinate]
            )
            if coordinate[0] < 2:
                self.assertEqual(inverse, direct.replace("that line is ready", "that line isn't ready"))
            else:
                self.assertEqual(inverse, direct.replace("it's ready to go", "it's not ready to go"))
            self.assertNotEqual(direct, inverse)
            self.assertTrue(updated.startswith(direct + " "))
            self.assertIn("just acknowledge it", updated[len(direct):])

    def test_matched_rows_keep_both_topics_in_the_same_history(self):
        self.assertEqual(self.index.rows.shape, (4, 4, 24))
        self.assertEqual(self.index.targets.shape, (4, 4, 24, 3))
        for style, phrase, column in np.ndindex(self.index.rows.shape):
            missing, offset = divmod(column, 12)
            ready_side, offset = divmod(offset, 6)
            reverse, mode = divmod(offset, 3)
            states = (3, missing + 1) if not ready_side else (missing + 1, 3)
            full = (style, phrase, *states, reverse, mode)
            row = self.index.rows[style, phrase, column]
            peer = self.index.rows[style, phrase ^ 1, column]
            self.assertEqual(row, self.index.all_rows[full])
            self.assertEqual(self.prompts[row][:-1], self.prompts[peer][:-1])
            decisions = self.index.targets[style, (phrase, phrase ^ 1), column, 1]
            self.assertEqual(sorted(decisions), [2, 2] if mode == 2 else [0, 1])

    def test_recount_matches_all_frozen_arrays(self):
        parsed = key.recount(self.hashes)
        self.assertEqual(self.index.all_rows.shape, (4, 4, 4, 4, 2, 3))
        self.assertEqual(self.index.all_targets.shape, (4, 4, 4, 4, 2, 3, 3))
        for field in ("rows", "targets", "all_rows", "all_targets"):
            first, second = getattr(self.index, field), getattr(parsed, field)
            for array in (first, second):
                self.assertFalse(array.flags.writeable)
                self.assertEqual(array.dtype, np.int64)
            np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(np.sort(parsed.all_rows.ravel()), np.arange(1536))
        self.assertEqual(len(np.unique(parsed.rows)), 384)

    def test_invalid_joins_and_changed_contract_are_rejected(self):
        modified = self.hashes.copy()
        modified[0, 0] ^= 1
        for read in (key.panel, key.recount):
            for invalid in (modified, self.hashes[::-1], self.hashes[:-1], self.hashes.astype(np.int32), None):
                with self.assertRaises(ValueError):
                    read(invalid)
        for pin in ("_PLAN_SHA", "_TEXT_SHA"):
            with patch.object(surface, pin, "0" * 64), self.assertRaises(ValueError):
                surface.public_prompts()

    def test_recount_rejects_ambiguous_instructions_and_misbound_quotes(self):
        def history(style, mode):
            return self.prompts[self.index.all_rows[style, 0, 3, 1, 0, mode]][1][1]

        printer, press = history(0, 0), history(3, 0)
        invalid = [
            printer.replace("Both are required.", "Either will do."),
            printer.replace("and the editor has signed", "and the editor may have signed", 1),
            printer.replace(LINES[1], LINES[0]),
            press.replace("an offer to check", "an offer to print"),
            press.replace('"They are kind" has', '"The boy is clever" has'),
            press.replace(LINES[0], LINES[3]),
        ]
        for style in range(4):
            invalid.append(history(style, 1) + history(style, 2)[len(history(style, 0)):])
        for bad in invalid:
            with self.assertRaises(ValueError):
                key._read(surface._messages(bad, LINES[0]))
