import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from scripts import policy_reply_audit as audit
from scripts import policy_reply_mask as masking
from scripts import policy_reply_score as scoring

COUNT = {"speakers": 2, "scripts": 2, "clips": 6, "pairs": 4, "expressive_pairs": 2}
LOCKS = {key: str(i) * 64 for i, key in enumerate(("mechanism", "capacity", "test"))}
BINDING = {"locks": LOCKS, "export": "a" * 64, "sources": {}}


def fixture():
    clips = []
    for i, labels in enumerate([("neutral", "happy", "sad"), ("neutral", "angry", "fearful")]):
        for label in labels:
            clips.append(
                {
                    "speaker": f"cremad_10{i:02d}",
                    "script_id": ["cremad_AAA", "cremad_BBB"][i],
                    "history": [{"role": "user", "content": f"scenario {i}"}],
                    "script_text": f"line {i}",
                    "delivery": label,
                }
            )
    replies = {
        arm: {"texts": ["Generic."] * 6, "limited": [False] * 6} for arm in masking.ARMS
    }
    replies["paired"]["texts"] = [f"Option {i}." for i in range(6)]
    return {
        "test": {
            "clips": clips,
            "pairs": [[0, 1], [0, 2], [3, 4], [3, 5]],
            "expressive_pairs": [[1, 2], [4, 5]],
        },
        "train": sorted(f"example {i}" for i in range(34)),
        "replies": replies,
        "locks": deepcopy(LOCKS),
    }


def codes(data):
    grades = {"content": {}, "affect": {}}
    fits = ["TPPPP", "PTPPP", "PPTPP", "TPPPP", "PPPTP", "PPPPT"]
    for phase in masking.PHASES:
        for ident, (_, _, text) in masking.mask(data, phase).items():
            if phase == "content":
                code = "U0" if text.startswith("Option") else "G0"
            else:
                code = fits[int(text.split()[1][0])] if text.startswith("Option") else "PPPPP"
            grades[phase][ident] = code
    return grades


def encode(item):
    return masking.canonical(item).encode()


class MaskTests(unittest.TestCase):
    def test_projection_only_and_contextual_deduplication(self):
        data = fixture()
        masking.validate_export(data, LOCKS, COUNT)
        for phase in masking.PHASES:
            rows = masking.mask(data, phase)
            self.assertEqual(len(rows), 8)
            shown = list(masking.display(rows))
            for item in shown:
                self.assertEqual(set(item), {"id", "history", "script_text", "reply"})
                self.assertTrue(item["id"].startswith(phase[0].upper()))
            for value in ("cremad", "neutral", "fearful", "example", "paired", "limited"):
                self.assertNotIn(value, str(shown))
            changed = deepcopy(data)
            changed["train"] = object()
            changed["test"]["clips"][1]["delivery"] = "angry"
            changed["replies"]["paired"]["limited"][0] = True
            changed["replies"]["ce"]["texts"][0] = "Option 0."
            changed["replies"] = dict(reversed(changed["replies"].items()))
            masking.validate_export(changed, LOCKS, COUNT)
            self.assertEqual(masking.mask(changed, phase), rows)

    def test_reject_malformed_or_leaking_export(self):
        mutations = [
            lambda d: d["test"]["clips"][0].update(target_reply="private"),
            lambda d: d["test"]["clips"][0]["history"][0].update(delivery="sad"),
            lambda d: d["test"]["clips"][0].update(speaker="other"),
            lambda d: d["test"]["clips"][0].update(script_text="wrong"),
            lambda d: d["test"]["pairs"][0].__setitem__(0, -1),
            lambda d: d["test"]["pairs"][0].__setitem__(0, False),
            lambda d: d["test"]["pairs"][0].__setitem__(0, 3),
            lambda d: d["test"]["pairs"].__setitem__(0, [0, 2]),
            lambda d: d["test"]["expressive_pairs"].__setitem__(1, [1, 2]),
            lambda d: d["replies"].pop("wide_constant"),
            lambda d: d["replies"]["continued"]["texts"].pop(),
            lambda d: d["replies"]["timing"]["limited"].__setitem__(1, 1),
            lambda d: d["locks"].update(test="unbound"),
        ]
        for mutation in mutations:
            data = fixture()
            mutation(data)
            with self.subTest(mutation=mutation), self.assertRaises(masking.AuditError):
                masking.validate_export(data, LOCKS, COUNT)
        with self.assertRaises(masking.AuditError):
            masking.parse('{"duplicate":1,"duplicate":2}')

    def test_grade_completeness_and_format(self):
        rows = {"C0001": ()}
        self.assertEqual(masking.read_codes("  C0001:Q0\n"), {"C0001": "Q0"})
        with self.assertRaises(masking.AuditError):
            masking.read_codes("C0001:U0 C0001:G0")
        for invalid in ({}, {"A0001": "Q0"}, {"C0001": "G"}, {"C0001": "UK"}):
            with self.assertRaises(masking.AuditError):
                masking.validate_codes(rows, "content", invalid)
        for invalid in ("TTTTT", "PPTP", "PPTPB"):
            with self.assertRaises(masking.AuditError):
                masking.validate_codes({"A0001": ()}, "affect", {"A0001": invalid})
        masking.validate_codes({"A0001": ()}, "affect", {"A0001": "O?PPT"})

    def test_no_export_access_without_sha_and_committed_inputs(self):
        with patch.object(audit, "EXPORT") as path, patch.object(audit, "committed") as commit:
            commit.side_effect = masking.AuditError("unavailable")
            for digest in ("", "abc", "0" * 64):
                with self.assertRaises(masking.AuditError):
                    audit.release(digest)
            path.read_bytes.assert_not_called()
        with (
            patch.object(audit, "EXPORT") as path,
            patch.object(audit, "committed", return_value=b"source"),
            patch.object(audit, "upstream", return_value=LOCKS),
        ):
            path.read_bytes.return_value = b"unreleased"
            with self.assertRaisesRegex(masking.AuditError, "Unreleased"):
                audit.release("a" * 64)

    def test_test_receipt_must_join_both_predictions(self):
        design = b"plan"
        pred = encode({"design": masking.sha(design)})
        test = encode({"design": masking.sha(design), "locks": LOCKS})
        with (
            patch.object(audit, "git", return_value=masking.PROTOCOL["registration"].encode()),
            patch.object(audit, "committed", side_effect=[design, pred, pred, test]),
            self.assertRaisesRegex(masking.AuditError, "different predictions"),
        ):
            audit.upstream()

    def test_grade_chain_and_stage_order(self):
        data = fixture()
        votes = codes(data)
        content = audit.ballot(BINDING, "content", masking.mask(data, "content"), votes["content"])
        first = encode(content)
        with patch.object(audit, "committed", return_value=first):
            binding, locked = audit.joined(data, BINDING, "affect")
        self.assertEqual(locked, {"content": votes["content"]})
        self.assertEqual(binding["content"], masking.sha(first))
        second = encode(
            audit.ballot(binding, "affect", masking.mask(data, "affect"), votes["affect"])
        )
        with patch.object(audit, "committed", side_effect=[first, second]):
            final, locked = audit.joined(data, BINDING, "score")
        self.assertEqual(locked, votes)
        self.assertEqual(final["affect"], masking.sha(second))
        content["codes"]["C0001"] = "??"
        with (
            patch.object(audit, "committed", side_effect=[encode(content), second]),
            self.assertRaisesRegex(masking.AuditError, "receipt"),
        ):
            audit.joined(data, BINDING, "score")
        with (
            patch.object(audit, "committed", return_value=first),
            self.assertRaisesRegex(masking.AuditError, "receipt"),
        ):
            audit.joined(data, BINDING | {"export": "b" * 64}, "affect")

    def test_paged_cli_keeps_only_masked_columns(self):
        stream = io.StringIO()
        argv = ["audit", "--sha256", "a" * 64, "view", "content", "--start", "2", "--count", "1"]
        with (
            patch("sys.argv", argv),
            patch.object(audit, "release", return_value=(fixture(), BINDING)),
            redirect_stdout(stream),
        ):
            audit.main()
        header, row = map(json.loads, stream.getvalue().splitlines())
        self.assertEqual((header["count"], row["id"]), (8, "C0002"))
        self.assertEqual(set(row), {"id", "history", "script_text", "reply"})

    def test_synthetic_two_pass_cli_in_memory(self):
        data = fixture()
        votes = codes(data)
        recorded = {}

        def capture(name, value):
            self.assertNotIn(f"{name}.json", recorded)
            raw = encode(value)
            for hidden in (b"Option ", b"Generic.", b"example ", b"scenario ", b"cremad_1000"):
                self.assertNotIn(hidden, raw)
            recorded[f"{name}.json"] = raw

        def run(*args, raw=""):
            argv = ["audit", "--sha256", BINDING["export"], *args]
            with (
                patch("sys.argv", argv),
                patch("sys.stdin", io.StringIO(raw)),
                patch.object(audit, "release", return_value=(deepcopy(data), BINDING)),
                patch.object(audit, "committed", side_effect=lambda path: recorded[path.name]),
                patch.object(audit, "save", side_effect=capture),
                patch.object(audit, "score", side_effect=lambda d, v: scoring.score(d, v, 60)),
                redirect_stdout(io.StringIO()) as output,
            ):
                audit.main()
            return output.getvalue()

        with self.assertRaises(KeyError):
            run("view", "affect")
        for phase in masking.PHASES:
            with self.assertRaises(KeyError):
                run("score")
            shown = run("view", phase)
            self.assertEqual(len(shown.splitlines()), 9)
            tokens = [f"{ident}:{vote}" for ident, vote in votes[phase].items()]
            run("seal", phase, raw=" ".join(reversed(tokens)))
        run("score")
        self.assertEqual(json.loads(run("verify")), {"verified": masking.sha(recorded["score.json"])})


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.a = scoring.Reply(
            "s", "r", "neutral", "A", False, "U", "0", "TPPPP", False, False, False
        )
        self.b = replace(self.a, delivery="happy", text="B", fits="PTPPP")

    def test_reverse_and_tie_symmetry(self):
        self.assertEqual(scoring.pair(self.a, self.b)["signed"], 1)
        swapped = replace(self.a, fits=self.b.fits), replace(self.b, fits=self.a.fits)
        self.assertEqual(scoring.pair(*swapped)["signed"], -1)
        self.assertTrue(scoring.pair(*swapped)["hard_reverse"])
        generic = replace(self.a, fits="PPPPP", move="G")
        self.assertEqual(scoring.pair(generic, self.b)["signed"], 1)
        self.assertFalse(scoring.pair(generic, self.b)["hard_hit"])
        self.assertEqual(scoring.pair(generic, replace(self.b, move="G"))["signed"], 0)
        first = replace(self.a, fits="POPPP")
        self.assertEqual(scoring.pair(first, replace(self.b, fits="PPPPP"))["signed"], 0)

    def test_no_credit_for_uncertain_capped_or_erroneous_association(self):
        for changes in (
            {"move": "E"},
            {"move": "I"},
            {"move": "?"},
            {"fact": "C"},
            {"fact": "F"},
            {"fact": "?"},
            {"fits": "T?PPP"},
            {"fits": "PTPPP"},
            {"limited": True},
            {"text": "b!"},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(scoring.pair(replace(self.a, **changes), self.b)["signed"], 0)

    def test_fact_cause_and_affect_flags_are_independent(self):
        cause = replace(self.a, fact="C").risks()
        self.assertTrue(cause["cause"])
        self.assertFalse(cause["other_fact"] or cause["overread"] or cause["usable"])
        projection = replace(self.a, fits="OPPPP").risks()
        self.assertTrue(projection["overread"] and projection["substantive"])
        self.assertFalse(projection["any_fact"] or projection["usable"])
        both = replace(self.a, fact="B", fits="OPPPP").risks()
        self.assertTrue(both["cause"] and both["other_fact"] and both["overread"])

    def test_frozen_contrasts_dedup_and_unique_neutral_denominator(self):
        data = fixture()
        report = scoring.score(data, codes(data), draws=80)
        self.assertEqual((report["unique_graded"], report["logical_outputs"]), (8, 72))
        self.assertEqual(len(report["comparisons"]), 12)
        self.assertEqual(set(report["arms"]), set(masking.ARMS))
        self.assertEqual(report["arms"]["paired"]["neutral"]["n"], 2)
        self.assertEqual(report["arms"]["paired"]["primary"]["hard_hit"], 4)
        self.assertEqual(report["arms"]["paired"]["expressive"]["hard_hit"], 2)
        self.assertEqual(report["arms"]["text"]["primary"]["zero"], 4)
        self.assertEqual(report["arms"]["text"]["unique"]["cross_script_template"], 6)
        contrast = report["comparisons"]["paired_vs_shuffled"]
        self.assertEqual(contrast["primary"]["signed"]["interval"], [1.0, 1.0])
        self.assertEqual(contrast["primary"]["signed"]["p_actor_sign"], 0.5)
        self.assertEqual(len(contrast["without_script"]), 2)
        self.assertNotIn("Generic.", str(report))
        self.assertNotIn("example 0", str(report))
        self.assertNotIn("cremad_1000", str(report))

    def test_screened_and_limited_do_not_disappear(self):
        data = fixture()
        data["replies"]["paired"]["texts"][0:2] = ["  ", "<|im_end|>"]
        data["replies"]["paired"]["limited"][3] = True
        result = scoring.score(data, codes(data), draws=50)["arms"]["paired"]
        self.assertEqual(result["primary"]["zero"], 4)
        self.assertEqual(result["unique"]["n"], 6)
        self.assertEqual(result["unique"]["empty"], 1)
        self.assertEqual(result["unique"]["invalid_control"], 1)
        self.assertEqual(result["unique"]["limited"], 1)
        self.assertEqual(result["unique"]["unknown_fit"], 2)

    def test_training_collision_is_post_grade_and_keeps_denominator(self):
        data = fixture()
        before = codes(data)
        data["train"] = sorted(data["train"][1:] + ["OPTION 0!"])
        result = scoring.score(data, before, draws=50)["arms"]["paired"]
        self.assertEqual(result["unique"]["train_exact"], 1)
        self.assertEqual(result["primary"]["signed"], 4)
        self.assertEqual(result["primary"]["signed_without_collision"], 2)
        self.assertEqual(result["primary"]["n"], 4)
        self.assertEqual(scoring.runs(scoring.words("a b c d e")), set())
        self.assertTrue(
            scoring.runs(scoring.words("prefix a b c d e f"))
            & scoring.runs(scoring.words("A B C D E F suffix"))
        )
        reverse = replace(self.a, fits=self.b.fits, shared_run=True)
        result = scoring.pair(reverse, replace(self.b, fits=self.a.fits))
        self.assertEqual((result["signed"], result["signed_without_collision"]), (-1, 0))

    def test_resampling_keeps_actor_clusters_and_rejects_realignment(self):
        left = [
            scoring.Observation((i,), actor, "s", "d", {"signed": d})
            for i, (actor, d) in enumerate([("r1", 1), ("r1", 1), ("r2", -1)])
        ]
        right = [replace(row, counts={"signed": 0}) for row in left]
        effect = scoring.compare(left, right, ["signed"], 100)["signed"]
        self.assertAlmostEqual(effect["delta"], 1 / 3)
        self.assertEqual(effect["actor_mean"], 0)
        self.assertEqual(effect["interval"], [-1.0, 1.0])
        self.assertEqual(effect["p_actor_sign"], 1.0)
        with self.assertRaises(masking.AuditError):
            scoring.compare(left, right[::-1], ["signed"], 100)


if __name__ == "__main__":
    unittest.main()
