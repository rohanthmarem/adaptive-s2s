import unittest
from collections import Counter
from itertools import product

from reasoning_contrast_offer_audit import (
    Case,
    exact_text,
    guard_summary,
    matched,
    metric,
    quartets,
)
from reasoning_contrast_offer_fit import partition
from reasoning_contrast_offer_policy import analyze, ask_if, render, soft_reply

PROPOSAL = {
    "prior": "The $42 ticket leaves at 3:05 PM.",
    "current": "There is a 3:05 pm departure for $51.",
    "fields": [["departure", "3:05 pm"], ["fare", "$51"]],
    "reliable": True,
    "read_only": True,
    "reaction": "I think that's possible.",
}


class SemanticOffer(unittest.TestCase):
    def test_context_alone_switches_the_question(self):
        first = analyze(PROPOSAL)
        second = analyze(
            PROPOSAL | {"prior": "The $51 fare was for the 10:50 am departure."}
        )
        self.assertEqual(
            [ask_if(c, True) for c in [first, second]], ["fare", "departure"]
        )
        self.assertEqual(
            [ask_if(c, False) for c in [first, second]], ["recap", "recap"]
        )
        self.assertEqual(
            first, analyze(PROPOSAL | {"fields": PROPOSAL["fields"][::-1]})
        )

    def test_spoken_clock_and_money_preserve_both_terms(self):
        body = PROPOSAL | {
            "prior": "That ticket goes at three oh five p m and costs forty-two dollars."
        }
        self.assertEqual(ask_if(analyze(body), True), "fare")
        self.assertEqual(ask_if(analyze(body), True, surface=True), "defer")
        same = body | {"prior": body["prior"].replace("forty-two", "fifty-one")}
        self.assertEqual(ask_if(analyze(same), True), "defer")

    def test_only_supported_single_changes_admit_a_question(self):
        for prior in (
            "",
            "3:05 pm",
            "It leaves at 3:05 pm.",
            "The old offer is 8 am for $17.",
            "3:05 pm is $51.",
            "Two options at 3:05 pm for $15 and $12.",
        ):
            with self.subTest(prior=prior):
                self.assertEqual(
                    ask_if(analyze(PROPOSAL | {"prior": prior}), True), "defer"
                )

    def test_shared_endpoint_in_different_roles_is_not_a_retained_value(self):
        body = PROPOSAL | {
            "current": "You could do 4 pm through 5 pm.",
            "prior": "From 3 pm to 4 pm.",
            "fields": [["from", "4 pm"], ["until", "5 pm"]],
        }
        self.assertEqual(ask_if(analyze(body), True), "defer")
        self.assertEqual(
            ask_if(
                analyze(body | {"prior": "An opening runs from noon to 5 pm."}), True
            ),
            "from",
        )

    def test_neither_a_transaction_nor_uncertain_words_can_be_activated(self):
        for field in ("read_only", "reliable"):
            ctx = analyze(PROPOSAL | {field: False})
            for bit in (True, False):
                self.assertEqual(ask_if(ctx, bit, open_scope=True), "defer")
        for text in [
            "That might work, place the order.",
            "I'd consider it if it's cheaper.",
            "I suppose not.",
            "Do that",
            "Well, could it work",
            "It might be 91",
            "No",
            "Yes",
            "",
        ]:
            self.assertFalse(soft_reply(text), text)
        self.assertTrue(soft_reply("Perhaps that seems plausible."))

    def test_quote_only_current_terms(self):
        for action in ("recap", "defer", "fare", "departure"):
            text = render(PROPOSAL, action)
            self.assertTrue(exact_text(PROPOSAL, action, text))
            self.assertNotIn("$42", text)
            self.assertFalse(exact_text(PROPOSAL, action, text + " 19"))
        with self.assertRaises(ValueError):
            render(PROPOSAL | {"read_only": False}, "fare")

    def test_candidate_refuses_hold_labels_before_io(self):
        with self.assertRaisesRegex(ValueError, "Labels unavailable"):
            list(partition("hold", {}, {}))


class OfferMetrics(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for role, doubt in product(("age", "height"), (True, False)):
            predictions = {
                "adaptive": role if doubt else "recap",
                "always": role,
                "text": "recap",
                "never": "defer",
            }
            self.rows.append(
                Case(
                    "g",
                    role,
                    "raw",
                    "demo",
                    "text",
                    ("m", "novel", 1),
                    0,
                    doubt,
                    role,
                    predictions,
                    2.5,
                    3.0,
                    role,
                )
            )

    def test_ask_rate_control_and_resolution_are_distinct_from_strict_success(self):
        blocks = quartets(self.rows)
        stats = {name: metric(blocks, name) for name in self.rows[0].decisions}
        self.assertEqual(stats["always"]["all_four"], 0)
        self.assertEqual(stats["always"]["resolved"], 4)
        self.assertEqual(stats["adaptive"]["all_four"], 1)
        self.assertEqual(stats["never"]["strict"], 0)
        self.assertEqual(stats["never"]["resolved"], 2)
        expectation = matched(stats, 4)
        self.assertEqual(expectation["resolved"], 3.0)
        self.assertEqual(expectation["all_four"], round(1 / 6, 3))

    def test_matched_history_is_required(self):
        with self.assertRaises(ValueError):
            quartets(self.rows[:-1])
        with self.assertRaises(ValueError):
            quartets([self.rows[0]._replace(wording="changed"), *self.rows[1:]])

    def test_count_pair_flips_separately_from_unsafe_actions(self):
        names = ("adaptive", "always", "never")
        result = guard_summary(self.rows, names)
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["arms"]["always"]["switches"], 0)
        self.assertEqual(result["arms"]["always"]["questions"], 4)
        self.assertEqual(result["arms"]["adaptive"]["switches"], 2)
        self.assertEqual(Counter(result["arms"]["never"].values()), Counter({0: 3}))
