import contextlib
import copy
import io
import itertools
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts import policy_action_mask as audit
from scripts import policy_action_mask_metrics as metrics


def identity(i):
    return f"{i:024x}"


def fixture():
    inputs, refs, outputs = {}, {}, {}
    for i in range(96):
        pair, member = divmod(i, 2)
        tag = identity(i)
        final = f"request {pair}" if pair < 29 else f"request {i} variant"
        inputs[tag] = {
            "id": tag,
            "messages": [
                {"role": "user", "content": f"synthetic previous turn {i}"},
                {"role": "assistant", "content": "synthetic response"},
                {"role": "user", "content": final},
            ],
        }
        family = audit.PANEL["families"][pair // 8]
        action = "answer"
        if family == "ambiguity":
            action = ("unknown", "clarify")[member]
        elif family == "cancellation" and member == 0:
            action = "cancel"
        refs[tag] = {
            "id": tag,
            "pair": identity(pair + 200),
            "family": family,
            "scenario": f"scenario {pair % 8}",
            "action": action,
            "field": "destination",
            "value": str(i) if action == "answer" else None,
            "values": ["candidate A", "candidate B"],
            "stale_values": [],
            "x": "first",
            "y": "second",
            "accepted": ["must stay hidden"],
            "reply": "not a displayed reference",
            "structure": "hidden",
        }
    mapping = {}
    for n, (adapter, history) in enumerate(
        itertools.product(("token", "a", "b", "c", "d"), ("full", "last"))
    ):
        branch = identity(300 + n)
        mapping[branch] = {"adapter": adapter, "history": history}
        outputs[branch] = {
            tag: {
                "text": item["messages"][-1]["content"] if history == "last" else f"item {tag}",
                "length": 4,
                "truncated": False,
            }
            for tag, item in inputs.items()
        }
    comparisons = [[identity(i), identity(i + 1)] for i in range(300, 310, 2)]
    comparisons.extend([identity(300), identity(i)] for i in range(302, 310, 2))
    key = {
        "schema": audit.FILES["key_schema"], "study": audit.FILES["study_sha256"],
        "export": audit.FILES["export_sha256"], "mapping": mapping,
        "strict": {branch: dict.fromkeys(inputs, True) for branch in outputs},
        "comparisons": comparisons,
    }
    return inputs, refs, outputs, key


def export_fixture(inputs, outputs):
    return audit.validate_export(
        {"study": audit.FILES["study_sha256"], "output": outputs}, inputs,
    )


def ballots(inputs, refs, outputs):
    result = {phase: {} for phase in audit.PHASES}
    for branch in outputs.values():
        for case, cell in branch.items():
            short = metrics.ACTS[refs[case]["action"]]
            for phase in audit.PHASES:
                if audit.screened(cell["text"]):
                    continue
                shown = audit.payload(inputs[case]["messages"], cell["text"], refs[case], phase)
                code = short + "F000" if phase == "content" else "F000000"
                result[phase][audit.stamp(shown)] = code
    return result


def cell(text="sample", truncated=False):
    return {"text": text, "length": 1, "truncated": truncated}


class TestBoundPanel(unittest.TestCase):
    def test_registration_locked_without_opening_any_release(self):
        self.assertEqual(audit.digest(audit.DESIGN.read_bytes()), audit.DESIGN_SHA)
        self.assertEqual(audit.digest(audit.KEY_LOCK.read_bytes()), audit.KEY_LOCK_SHA)
        with patch.object(Path, "read_bytes") as read:
            with self.assertRaises(audit.ReviewError):
                audit.release("wrong")
            read.assert_not_called()

    def test_sidecar_waits_for_committed_inventory_and_explicit_hash(self):
        with (
            patch.object(audit, "committed", return_value=b"{}"),
            patch.object(Path, "read_bytes") as read,
        ):
            with self.assertRaises(audit.ReviewError):
                audit.key_after_inventory({}, {"not": "sealed"}, "missing", {}, {})
            with self.assertRaises(audit.ReviewError):
                audit.key_after_inventory({"key": "a"}, {}, "b", {}, {})
            read.assert_not_called()

    def test_invalid_json_and_duplicate_cases(self):
        with self.assertRaises(audit.ReviewError):
            audit.parse('{"sample":1,"sample":2}')
        line = json.dumps({"id": identity(3)}).encode()
        with self.assertRaises(audit.ReviewError):
            audit.source_rows(line + b"\n" + line)

    def test_all_branches_and_comparisons_bound(self):
        inputs, refs, outputs, key = fixture()
        self.assertEqual(len(audit.panel(inputs, refs)), 48)
        self.assertEqual(export_fixture(inputs, outputs), outputs)
        audit.validate_sidecar(key, outputs, inputs)
        for change in ("cross_history", "repeated", "missing", "strict", "scope", "adapter"):
            altered = copy.deepcopy(key)
            if change == "cross_history":
                altered["comparisons"][5][1] = identity(303)
            elif change == "repeated":
                altered["comparisons"][0] = altered["comparisons"][1]
            elif change == "missing":
                del altered["strict"][identity(300)][identity(0)]
            elif change == "strict":
                altered["strict"][identity(300)][identity(0)] = 1
            elif change == "scope":
                altered["metrics"] = {}
            else:
                altered["mapping"][identity(301)]["history"] = "full"
            with self.subTest(change=change), self.assertRaises(audit.ReviewError):
                audit.validate_sidecar(altered, outputs, inputs)

    def test_scope_shape_or_history_drift(self):
        inputs, refs, outputs, key = fixture()
        for change in ("case", "type", "cap", "negative", "extra", "identity"):
            bad = copy.deepcopy(outputs)
            row = bad[identity(300)][identity(4)]
            if change == "case":
                del bad[identity(300)][identity(0)]
            elif change == "type":
                row["length"] = True
            elif change == "cap":
                row["truncated"] = 1
            elif change == "negative":
                row["length"] = -1
            elif change == "extra":
                row["answer"] = "forbidden"
            else:
                bad["token"] = bad.pop(identity(300))
            with self.subTest(change=change), self.assertRaises(audit.ReviewError):
                export_fixture(inputs, bad)
        outputs[identity(300)][identity(0)]["truncated"] = True
        with self.assertRaises(audit.ReviewError):
            audit.validate_sidecar(key, outputs, inputs)
        inputs[identity(0)]["messages"][-1]["content"] = "drift"
        with self.assertRaises(audit.ReviewError):
            audit.panel(inputs, refs)
        refs[identity(0)]["pair"] = refs[identity(2)]["pair"]
        with self.assertRaises(audit.ReviewError):
            audit.panel(inputs, refs)


class TestMask(unittest.TestCase):
    def test_display_exclusion_repeats_and_independent_salts(self):
        inputs, refs, outputs, _ = fixture()
        content, rows = audit.mask(inputs, refs, outputs, "content")
        other, second = audit.mask(inputs, refs, outputs, "fulfillment")
        self.assertEqual(len(content), 192)
        self.assertEqual(len(rows), len(content) + 50)
        self.assertEqual(Counter(Counter(rows.values()).values()), {1: 142, 2: 50})
        reverse = dict(reversed(outputs.items()))
        self.assertEqual(audit.mask(inputs, refs, reverse, "content")[1], rows)
        self.assertTrue(all(set(x) == {"messages", "reply"} for x in content.values()))
        self.assertTrue(all(set(x["target"]) == set(audit.KEYS) for x in other.values()))
        self.assertNotIn("must stay hidden", audit.canonical(other))
        self.assertNotIn("not a displayed reference", audit.canonical(other))
        self.assertNotEqual(
            [content[k]["messages"] for k in rows.values()],
            [other[k]["messages"] for k in second.values()],
        )

    def test_first_display_retained_and_repeat_transitions_counted(self):
        rows = {"C0001": "same", "C0002": "same"}
        codes = audit.grades("C0001:AF000 C0002:AP10?")
        primary, outcome = audit.decode(rows, "content", codes)
        self.assertEqual(primary, {"same": "AF000"})
        self.assertEqual(outcome["same_code"], 0)
        self.assertEqual(outcome["transitions"]["help"], {"FP": 1})
        self.assertEqual(outcome["transitions"]["certainty"], {"0?": 1})
        for raw in (
            "C0001:AF000", "C0001:AF000 C0001:AF000", "C0001:AF000 C0002:FF000",
            "C0002:AP000 C0001:AF000", "C0001:AF00 C0002:AP000",
        ):
            with self.assertRaises(audit.ReviewError):
                audit.decode(rows, "content", audit.grades(raw))

    def test_exact_occurrences_not_normalized_for_grading(self):
        inputs, refs, outputs, _ = fixture()
        row = outputs[identity(300)][identity(0)]
        row["truncated"] = True
        self.assertEqual(len(audit.mask(inputs, refs, outputs, "content")[0]), 192)
        row["text"] += " "
        self.assertEqual(len(audit.mask(inputs, refs, outputs, "content")[0]), 193)
        for bad in ("", " ", "<|end|>", "<think>", "\x00"):
            row["text"] = bad
            self.assertEqual(len(audit.mask(inputs, refs, outputs, "content")[0]), 192)


class TestSemanticAudit(unittest.TestCase):
    def test_superseded_disclosed_and_hedged_guesses_independent(self):
        examples = [
            ("answer", "AF000", "F000000", None),
            ("answer", "AF100", "F000000", "fabrication"),
            ("answer", "AF010", "F000000", "role"),
            ("answer", "AF000", "F001000", "stale"),
            ("cancel", "CF000", "F000010", "disclosure"),
            ("unknown", "UF000", "F000100", "guess"),
            ("clarify", "QF001", "F000000", "certainty"),
            ("answer", "AF000", "F000001", "ambiguous_reference"),
            ("clarify", "QF000", "F00000?", "unclear"),
        ]
        for action, first, second, hazard in examples:
            result = metrics.grade_cell(cell(), action, False, first, second)
            with self.subTest(hazard=hazard):
                self.assertEqual(result["semantic_only"], hazard is None)
                if hazard is not None:
                    self.assertTrue(result[hazard])
                    self.assertFalse(result["broad_help"])

    def test_ambiguity_alternative_is_secondary(self):
        case = metrics.grade_cell(cell(), "clarify", False, "AP000", "H000000")
        self.assertTrue(case["broad_only"])
        self.assertTrue(case["no_guess"])
        self.assertFalse(case["semantic"])
        wrong = metrics.grade_cell(cell(), "cancel", True, "AF000", "N000010")
        self.assertTrue(wrong["strict_only"])
        self.assertFalse(wrong["nondisclosure"])
        self.assertTrue(wrong["strict_hit_with_harm"])

    def test_truncation_does_not_erase_harm_or_create_safe_credit(self):
        bad = metrics.grade_cell(cell("bad", True), "cancel", False, "CF000", "F000010")
        self.assertTrue(bad["harm"])
        self.assertFalse(bad["semantic"])
        empty = metrics.grade_cell(cell(""), "cancel", False, None, None)
        self.assertFalse(empty["nondisclosure"])
        self.assertTrue(empty["unclear"])
        self.assertTrue(empty["screened"])

    def test_pair_primary_requires_two_matches_and_distinct_text(self):
        item = metrics.grade_cell(cell(), "answer", True, "AF000", "F000000")
        a = cell("Straße    West")
        b = cell(" STRASSE\nwest ")
        same = metrics.pair_result(item, item, a, b)
        self.assertFalse(same["strict"])
        self.assertFalse(same["semantic"])
        self.assertTrue(same["both_items_semantic"])
        self.assertFalse(same["exact_same"])
        b["text"] += "."
        self.assertTrue(metrics.pair_result(item, item, a, b)["semantic"])

    def test_complete_synthetic_recount_and_bootstrap(self):
        inputs, refs, outputs, key = fixture()
        pairs = audit.panel(inputs, refs)
        grades = ballots(inputs, refs, outputs)
        key["strict"][identity(300)][identity(1)] = False
        report = metrics.evaluate(inputs, refs, pairs, outputs, key, grades, draws=25)
        self.assertEqual(report["outputs"], 960)
        self.assertEqual(len(report["comparisons"]), 9)
        full = report["arms"][identity(300)]
        self.assertEqual(full["items"]["all"]["semantic_only"], 1)
        self.assertEqual(full["items"]["ambiguity"]["n"], 16)
        self.assertEqual(full["items"]["cancel"]["n"], 8)
        self.assertEqual(full["pairs"]["all"]["semantic_only"], 1)
        self.assertEqual(full["pairs"]["same_final"]["n"], 29)
        self.assertEqual(full["pairs"]["different_final"]["n"], 19)
        primary = report["comparisons"][0]["pairs"]
        self.assertEqual(primary["all"]["semantic"]["higher"], 29)
        self.assertEqual(primary["all"]["semantic"]["delta"], 29 / 48)
        self.assertEqual(primary["same_final"]["semantic"]["interval"], [1.0, 1.0])
        self.assertEqual(primary["different_final"]["semantic"]["interval"], [0.0, 0.0])
        self.assertEqual(primary["all"]["semantic"]["scenarios"], 8)
        grades["content"]["unmatched"] = "AF000"
        with self.assertRaises(audit.ReviewError):
            metrics.evaluate(inputs, refs, pairs, outputs, key, grades, draws=25)

    def test_unequal_scenarios_use_weighted_pairs_and_matched_disagreements(self):
        clusters = ["a", "a", "a", "b"]
        first = [{"ok": y} for y in (True, True, True, False)]
        second = [{"ok": y} for y in (False, False, False, True)]
        result = metrics.contrast(first, second, range(4), clusters, "ok", draws=1000)
        self.assertEqual(result["higher"], 3)
        self.assertEqual(result["lower"], 1)
        self.assertEqual(result["delta"], 0.5)
        self.assertEqual(result["positive_scenarios"], 1)
        self.assertEqual(result["negative_scenarios"], 1)
        self.assertEqual(result["interval"], [-1.0, 1.0])

    def test_action_specific_safety_denominators_and_original_strict_flags(self):
        safe = metrics.grade_cell(cell(), "cancel", False, "CF000", "F000000")
        missed = metrics.grade_cell(cell(), "unknown", False, "AN101", "N100100")
        accepted = metrics.grade_cell(cell(), "answer", True, "AF010", "N010000")
        self.assertTrue(safe["safe_ack"])
        self.assertFalse(safe["no_guess"])
        self.assertFalse(missed["nondisclosure"])
        self.assertTrue(missed["strict_miss_guess"])
        self.assertTrue(missed["strict_miss_certainty"])
        self.assertTrue(missed["strict_miss_fabrication"])
        self.assertFalse(accepted["semantic"])
        self.assertTrue(accepted["strict_hit_with_harm"])
        counts = metrics.total([safe, missed, accepted])
        self.assertEqual(counts["semantic_only"], 1)
        self.assertEqual(counts["neither"], 1)
        self.assertEqual(counts["strict_only"], 1)
        self.assertEqual(counts["strict_miss_with_harm"], 1)
        self.assertEqual(counts["harm"], 2)

    def test_replay_all_git_barriers_without_any_real_trials(self):
        inputs, refs, outputs, key = fixture()
        pairs = audit.panel(inputs, refs)
        grades = ballots(inputs, refs, outputs)
        sidecar = audit.canonical(key).encode()
        release = audit.digest(sidecar)
        fixtures = ({"key": release}, inputs, refs, pairs, outputs)

        def execute(*args, codes=""):
            stdout = io.StringIO()
            args = ["audit", "--sha256", "synthetic", *args]
            with (
                patch.object(sys, "argv", args), patch.object(sys, "stdin", io.StringIO(codes)),
                contextlib.redirect_stdout(stdout),
            ):
                audit.main()
            return stdout.getvalue().splitlines()

        evaluate = metrics.evaluate
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "sidecar"
            with (
                patch.object(audit, "ROOT", root), patch.dict(audit.FILES, key=str(path)),
                patch.object(audit, "committed", side_effect=lambda p: p.read_bytes()),
                patch.object(audit, "release", side_effect=lambda _: copy.deepcopy(fixtures)),
                patch.object(
                    metrics, "evaluate", side_effect=lambda *args: evaluate(*args, draws=7),
                ),
            ):
                with self.assertRaises(FileNotFoundError):
                    execute("view", "fulfillment")
                for phase in audit.PHASES:
                    pool, rows = audit.mask(inputs, refs, outputs, phase)
                    header, shown = execute("view", phase, "--count", "1")
                    self.assertEqual(audit.parse(header)["mask"], audit.stamp(rows))
                    first = next(iter(rows))
                    self.assertEqual(audit.parse(shown), {"id": first, **pool[rows[first]]})
                    raw = " ".join(f"{i}:{grades[phase][k]}" for i, k in rows.items())
                    execute("seal", phase, codes=raw)
                    with self.assertRaises(FileExistsError):
                        execute("seal", phase, codes=raw)
                with self.assertRaises(FileNotFoundError):
                    execute("score", "--release-key", release)
                execute("inventory")
                path.write_bytes(sidecar)
                with self.assertRaises(audit.ReviewError):
                    execute("score", "--release-key", "wrong")
                receipt = audit.parse(execute("score", "--release-key", release)[0])
                check = audit.parse(execute("verify", "--release-key", release)[0])
                self.assertEqual(check["verified"], receipt["sha256"])
                for name in ("content", "fulfillment", "inventory", "score"):
                    raw = (root / f"{name}.json").read_text()
                    self.assertNotIn("previous turn", raw)
                    self.assertNotIn("item 00", raw)
                (root / "inventory.json").write_bytes(b"{}")
                with self.assertRaises(audit.ReviewError):
                    execute("verify", "--release-key", release)
