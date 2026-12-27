import unittest

from scripts import v6_prosem as ps
from scripts import v6_translate_corpus as corpus
from scripts import v6_translate_metrics as metrics


def example():
    return [
        ps.Example(0, "pred", "가", ps.LABELS.index("wh"), "Who is going?"),
        ps.Example(1, "pred", "가", ps.LABELS.index("yn"), "Is he going?"),
        ps.Example(2, "pred", "나", ps.LABELS.index("s"), "All set."),
        ps.Example(3, "pred", "나", ps.LABELS.index("r"), "All set?"),
    ]


def score(rows, texts):
    assignment = corpus.assignment(rows)
    logp = [[-.3 if k == i else -.9 for k in range(2)] + [0, 0] for i in assignment]
    return metrics.grade(rows, texts, logp, [False] * len(rows))


class TranslationMeasures(unittest.TestCase):
    def test_effective_order_char_fscore_rewards_recall_and_preserves_question_marks(self):
        self.assertEqual(metrics.chrf("A b", "aB"), 1)
        self.assertEqual(metrics.chrf("", "a"), 0)
        self.assertEqual(metrics.chrf(" ", ""), 0)
        self.assertEqual(metrics.chrf("a", "b"), 0)
        self.assertAlmostEqual(metrics.chrf("a", "abc"), 5 / 13)
        self.assertAlmostEqual(metrics.chrf("abc", "a"), 5 / 7)
        self.assertLess(metrics.chrf("Hi!", "Hi?"), 1)
        self.assertEqual(metrics.chrf("Hi!", "Hi?", True), 1)
        self.assertAlmostEqual(metrics.chrf("xxx", "xx"), 5 * (2/3+.5)/2 / (4*(2/3+.5)/2 + 1))

    def test_exact_pair_reversal_and_status_of_words_without_punctuation(self):
        rows = example()
        gold = [r.english for r in rows]
        result, pairs = score(rows, gold)
        self.assertEqual(result["free"]["global"], 2)
        self.assertEqual(result["free"]["words_global"], 1)
        self.assertEqual(result["free"]["opposite"], 0)
        self.assertEqual(result["free"]["wh_yn_first"], 1)
        self.assertEqual(result["free"]["top"], 4)
        self.assertEqual(result["likelihood"]["top"], 4)
        self.assertEqual(result["free"]["mean_chrf"], 1)
        self.assertEqual(result["free"]["shared_recall"], 1)
        self.assertEqual([p["global"] for p in pairs], [True, True])
        reversed_scores, _ = score(rows, [gold[i] for i in (1, 0, 3, 2)])
        self.assertEqual(reversed_scores["free"]["global"], 0)
        self.assertEqual(reversed_scores["free"]["opposite"], 2)

    def test_unchanged_text_cannot_solve_a_pair_or_move_the_directional_score(self):
        rows = example()
        result, _ = score(rows, ["Who is going?"] * 2 + ["All set."] * 2)
        self.assertEqual(result["free"]["global"], 0)
        self.assertEqual(result["free"]["direction"], 0)
        self.assertEqual(result["free"]["ties"], 2)
        self.assertEqual(result["free"]["different"], 0)

    def test_three_options_and_equal_references_count_as_tied_failures(self):
        rows = example()[:2]
        rows.append(ps.Example(2, "pred", "가", ps.LABELS.index("s"), rows[0].english))
        choices = corpus.options(rows)
        lp = [[-1 if x == row.english else -2 for x in refs] + [0]
              for row, refs in zip(rows, choices)]
        result, pairs = metrics.grade(rows, [r.english for r in rows], lp, [False] * 3)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(result["free"]["top"], 1)
        self.assertEqual(result["free"]["global"], 2)
        self.assertEqual(result["free"]["identical"], 1)
        self.assertEqual(result["likelihood"]["global"], 2)
        self.assertEqual(result["likelihood"]["top"], 1)

    def test_valid_pairs_must_be_aligned_across_arms(self):
        rows = example()
        _, pairs = score(rows, [x.english for x in rows])
        with self.assertRaises(ValueError):
            metrics.compare(pairs, pairs[::-1], 30)
        with self.assertRaises(ValueError):
            metrics.compare(pairs, pairs[:1], 30)

    def test_predicate_bootstrap_keeps_both_readers_and_reports_the_pair_denominator(self):
        rows = example()
        _, yes = score(rows, [x.english for x in rows])
        _, no = score(rows, [""] * len(rows))
        r = metrics.compare(yes + yes, no + yes, 40)
        self.assertEqual(r["predicates"], 1)
        self.assertEqual(r["pairs"], 4)
        self.assertEqual(r["global"]["wins"], 2)
        self.assertEqual(r["global"]["losses"], 0)
        self.assertEqual(r["global"]["ci"], [.5, .5])
