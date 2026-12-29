import unittest
from collections import Counter

from inkling_duplex import reply_draft_trace as draft


EOS, PAD = 248046, 248044


def padded(tokens, width):
    return [*tokens, *([-1] * (width - len(tokens)))]


def block(table, confirmed, limit=16):
    state = table.initial
    for token in confirmed:
        state = table.observe(state, token)
    return table.propose(state, limit)


class InputTests(unittest.TestCase):
    def test_bad_training_rows_never_enter_the_bank(self):
        for row in (
            [], [EOS], [7], [7, PAD], [7, EOS, 2, EOS], [False, EOS], [7.0, EOS],
            [248045, EOS], [7, -1, 3, EOS], [-2, EOS], [248320, EOS],
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                draft._rows([padded(row, 64)], 1, 64)

    def test_no_early_stop_padding_hole_or_silent_truncation(self):
        for row in ([1], [PAD, 2], [EOS, PAD], [1, -1, PAD], [True, EOS], [248320, EOS], [-2]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                draft._rows([padded(row, 192)], 1, 192)
        capped = [12] * 192
        for row in ([EOS], [PAD], [248045, EOS], capped, [*capped[:-1], EOS]):
            self.assertEqual(draft._rows([padded(row, 192)], 1, 192), [tuple(row)])

    def test_incomplete_panel_or_prompt_injection_is_rejected(self):
        train = [padded([7, 8, EOS], 64)] * 640
        arms = {key: [padded([EOS], 192)] * n for key, n in draft.ARMS.items()}
        for chosen, generated in (
            (train[:-1], arms), ([train[0][:-1]] * 640, arms), (train, {}),
            (train, arms | {"prompts": []}), (train, arms | {"dpo": arms["dpo"][:-1]}),
            (train, arms | {"no_cue": arms["ce"]}),
        ):
            with self.assertRaises(ValueError):
                draft.simulate(chosen, generated)


class RetrievalTests(unittest.TestCase):
    def test_start_anchor_then_longest_confirmed_suffix(self):
        table = draft._Suffix([(7, 8, 9, EOS), (1, 7, 4, EOS), (2, 7, 6, EOS), (3, 7, 6, EOS)])
        self.assertEqual(block(table, [7]), (8, 9))
        self.assertEqual(block(table, [55, 7]), (6,))
        self.assertEqual(block(table, [55, 1, 7]), (4,))
        self.assertEqual(block(table, [55]), ())
        self.assertEqual(block(table, [7, 8, 9]), ())

    def test_tie_is_independent_of_row_order_and_never_joins_answers(self):
        rows = [(1, 2, 5, EOS), (1, 3, 6, EOS), (5, 7, EOS)]
        for train in (rows, rows[::-1]):
            self.assertEqual(block(draft._Suffix(train), [1]), (2, 5))

    def test_controls_keep_position_counts_but_break_context(self):
        rows = [(i, i + 10, i + 20, EOS) for i in range(10)] + [(9, 19, EOS)]
        mixed = draft._shuffle(rows)
        self.assertEqual(mixed, draft._shuffle(rows))
        self.assertNotEqual(set(mixed), set(rows))
        self.assertEqual(list(map(len, mixed)), list(map(len, rows)))
        for j in range(4):
            self.assertEqual(
                Counter(r[j] for r in rows if j < len(r)),
                Counter(r[j] for r in mixed if j < len(r)),
            )
        plain = draft._Position(rows)
        self.assertEqual(block(plain, [1]), block(plain, [7]))
        self.assertEqual(block(plain, [1]), (19, 20))


class AccountingTests(unittest.TestCase):
    def test_a_stop_from_prefill_never_earns_a_free_token(self):
        scores = draft._score(draft._Suffix([(1, EOS)]), [(EOS,), (PAD,)], 4)
        self.assertEqual(scores["target_calls"], 2)
        self.assertEqual(scores["prefills"], 2)
        self.assertEqual(scores["proposed"], 0)

    def test_full_match_emits_exactly_one_bonus_even_at_stop(self):
        row = (3, 4, 5, 6, 7, 8, EOS)
        scores = draft._score(draft._Suffix([row]), [row], 2)
        self.assertEqual(scores["accepted_prefixes"], [0, 0, 2])
        self.assertEqual(scores["after_prefill_prefixes"], [0, 0, 1])
        self.assertEqual(scores["target_calls"], 3)
        self.assertEqual(scores["bonuses"], 2)
        self.assertEqual(scores["corrections"], 0)
        self.assertEqual(scores["extra_head_rows"], 0)

    def test_rejected_tokens_never_seed_the_next_block(self):
        table = draft._Suffix([(1, 2, 3, 4, 5, EOS), (6, 2, 9, 8, 7, EOS)])
        scores = draft._score(table, [(1, 2, 9, 8, 7, EOS)], 4)
        self.assertEqual(scores["accepted_prefixes"], [0, 1, 1, 0, 0])
        self.assertEqual(scores["after_prefill_prefixes"], [0, 1, 0, 0, 0])
        self.assertEqual(scores["target_calls"], 3)
        self.assertEqual(scores["corrections"], 1)
        self.assertEqual(scores["bonuses"], 1)
        self.assertEqual(scores["extra_head_rows"], 3)
        self.assertEqual(scores["live_rewinds"], 1)
        self.assertEqual(scores["rewind_positions"], 3)
        self.assertEqual(scores["snapshot_replay_positions"], 2)

    def test_terminal_rejection_does_not_peek_at_remaining_answer_length(self):
        table = draft._Suffix([(3, 4, 5, 6, 7, 8, EOS)])
        for stop in (EOS, PAD):
            scores = draft._score(table, [(3, stop)], 16)
            self.assertEqual(scores["proposed"], 5)
            self.assertEqual(scores["accepted_prefixes"][0], 1)
            self.assertEqual(scores["target_calls"], 2)
            self.assertEqual(scores["live_rewinds"], 0)
            self.assertEqual(scores["extra_head_rows"], 5)

    def test_matching_tokens_after_a_mismatch_need_a_fresh_verification(self):
        table = draft._Suffix([(4, 5, 6, 7, 8, EOS)])
        scores = draft._score(table, [(4, 99, 6, 7, 8, EOS)], 4)
        self.assertEqual(scores["proposal_lengths"], [0, 0, 1, 0, 1])
        self.assertEqual(scores["live_rewind_depths"], [0, 0, 0, 0, 1])
        self.assertEqual(scores["after_prefill_prefixes"], [1, 0, 0, 0, 0])
        self.assertEqual(scores["single_decodes"], 1)
        self.assertEqual(scores["target_calls"], 4)

    def test_known_cap_reserves_one_native_output(self):
        table = draft._Suffix([(3, 4, 5, 6, EOS)])
        scores = draft._score(table, [(1,) * 189 + (3, 4, 5)], 16)
        self.assertEqual(scores["proposed"], 1)
        self.assertEqual(scores["target_calls"], 191)
        self.assertEqual(scores["bonuses"], 1)

    def test_no_lookup_learning_between_held_rows(self):
        table = draft._Suffix([(3, 4, EOS)])
        scores = draft._score(table, [(5, 6, 7, EOS)] * 3, 8)
        self.assertEqual(scores["proposed"], 0)
        self.assertEqual(scores["target_calls"], 12)

    def test_p41_arms_keep_separate_denominators_without_ids(self):
        train = [padded([1, 2, 3, EOS], 64)] * 640
        arms = {k: [padded([1, 2, 3, EOS], 192)] * n for k, n in draft.ARMS.items()}
        report = draft.simulate(train, arms)
        self.assertEqual(set(report), {"base", "ce", "dpo", "no_cue", "no_preference"})
        for arm, methods in report.items():
            self.assertEqual(set(methods), {"train", "shuffled", "position"})
            for budgets in methods.values():
                self.assertEqual(set(budgets), {2, 4, 8, 16})
                for counts in budgets.values():
                    self.assertEqual(counts["native_calls"], 4 * len(arms[arm]))
                    self.assertEqual(counts["target_calls"], 2 * len(arms[arm]))
                    self.assertEqual(counts["accepted"], 2 * len(arms[arm]))
                    self.assertNotIn("tokens", counts)
