import io
import re
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import patch

from scripts import policy_reply_mask as original
from scripts import policy_reply_scale as audit
from scripts import policy_reply_scale_export as export
from scripts import policy_reply_scale_metrics as metrics
from scripts import policy_reply_score as frozen

FITS = ("TPPPP", "PTPPP", "PPTPP", "TPPPP", "PPPTP", "PPPPT")
HASH = "a" * 64
BINDING = {"branch": "late", "export": HASH}


def fixture():
    clips = []
    for index, label in enumerate(("neutral", "happy", "sad", "neutral", "angry", "fearful")):
        group = index // 3
        clips.append({
            "speaker": f"cremad_100{group}",
            "script_id": ("cremad_AAA", "cremad_BBB")[group],
            "history": [{"role": "user", "text": f"context {group}"}],
            "script_text": f"line {group}",
            "delivery": label,
        })
    panel = {
        "clips": clips,
        "pairs": [[0, 1], [0, 2], [3, 4], [3, 5]],
        "expressive_pairs": [[1, 2], [4, 5]],
    }
    old = [f"prior {i}" for i in range(6)]
    texts = {
        "paired": [old[0], "new 1", "new 2", old[3], "new 4", "new 5"],
        "shuffled": [old[i] for i in (1, 0, 2, 4, 3, 5)],
        "timing": ["", "new 1", "<|stop|>", "generic", "question", "claim"],
        "text": ["constant"] * 6,
        "paired_08": old,
    }
    replies = {k: {"texts": v, "limited": [False] * 6} for k, v in texts.items()}
    replies["timing"]["limited"][1] = True
    previous = {original.display_key(c, "constant"): ("G0", "PPPPP") for c in clips}
    grades = {}
    for i, clip in enumerate(clips):
        previous[original.display_key(clip, old[i])] = ("U0", FITS[i])
        grades[original.display_key(clip, texts["paired"][i])] = ("U0", FITS[i])
    for text, code in (("generic", "G0"), ("question", "QF"), ("claim", "UB")):
        grades[original.display_key(clips[3], text)] = (code, "O?MPM")
    data = {"test": panel, "replies": replies, "train": sorted(f"example {i}" for i in range(34))}
    prior = list(frozen.responses(clips, replies["paired_08"], previous, set(), set()))
    return data, previous, grades | previous, frozen.summarize(panel, prior)[1]


def reference(data):
    results = {}
    for arm, rows in data["replies"].items():
        summary = {"unique": {"at_limit": sum(rows["limited"])}}
        words = [re.findall(r"[^\W_]+", t.casefold()) for t in rows["texts"]]
        for group, field in metrics.PANELS.items():
            pairs = data["test"][field]
            summary[group] = {
                "pairs": len(pairs),
                "same": sum(words[i] == words[j] for i, j in pairs),
                "both": 0,
                "free": 0,
                "free_opposite": 0,
            }
        results[arm] = summary
    return {"arms": results}


def record():
    arms = export.SCALE["arms"]
    names = arms + export.SCALE["controls"]
    files = {key + ".npz": HASH for key in names}
    files.update({key + ext: HASH for key in arms for ext in (".pt", "_dev.npy")})
    lock = {
        "design": HASH,
        "plan": export.LATE["primary_plan_sha256"],
        "job": export.LATE["job"],
        "source": export.LATE["payload_sha256"],
        "hardware": export.LATE["hardware"],
        "reviewer": HASH,
        "inputs": export.SCALE["base"]["reply_inputs"],
        "study": export.SCALE["study"],
        "outputs": files,
        "seconds": export.SCALE["deadline_seconds"] + 1,
        "late_by_seconds": 1,
        "primary_eligible": False,
    }
    result = {
        "design": HASH,
        "lock": HASH,
        "gate": {"time_passed": False, "eligible": False, "promote": False},
        "arms": dict.fromkeys([*names, export.BASELINE]),
    }
    return lock, result


class ScaleExportTests(unittest.TestCase):
    def test_branch_and_freeze(self):
        lock, result = record()
        export.check_record("late", lock, result, HASH, HASH, HASH)
        for mutation in (
            {"seconds": export.SCALE["deadline_seconds"]},
            {"seconds": export.LATE["maximum_seconds"] + 1},
            {"reviewer": "b" * 64},
            {"job": "b" * 32},
            {"primary_eligible": True},
            {"outputs": {}},
            {"source": HASH},
            {"inputs": HASH},
        ):
            with self.subTest(mutation=mutation), self.assertRaises(original.AuditError):
                export.check_record("late", lock | mutation, result, HASH, HASH, HASH)
        for mutation in ({"gate": result["gate"] | {"promote": True}}, {"lock": "b" * 64}):
            with self.assertRaises(original.AuditError):
                export.check_record("late", lock, result | mutation, HASH, HASH, HASH)
        design = export.LATE["primary_plan_sha256"]
        del lock["primary_eligible"], lock["late_by_seconds"]
        lock["design"] = result["design"] = design
        result["gate"] = {"passed": False}
        with self.assertRaises(original.AuditError):
            export.check_record("scale", lock, result, design, HASH, HASH)
        lock["seconds"] -= 1
        export.check_record("scale", lock, result, design, HASH, HASH)

    def test_projection_checks_lexical_and_limit_counts_and_text_invariance(self):
        data, _, _, _ = fixture()
        expected = reference(data)
        export.verify_outputs(data["test"], data["replies"], expected)
        for change in (
            lambda r: r["timing"]["limited"].__setitem__(1, False),
            lambda r: r["timing"]["limited"].__setitem__(1, 1),
            lambda r: r["text"]["texts"].__setitem__(2, "Constant!"),
            lambda r: r["paired"]["texts"].__setitem__(1, "prior 0"),
            lambda r: r["paired"].update(prompt="injected"),
            lambda r: r.pop("shuffled"),
        ):
            replies = deepcopy(data["replies"])
            change(replies)
            with self.assertRaises(original.AuditError):
                export.verify_outputs(data["test"], replies, expected)

    def test_parent_hash_and_exact_schema_before_review(self):
        data, _, _, _ = fixture()
        old = {"test": data["test"], "replies": {"paired": data["replies"]["paired_08"]}}
        old["train"] = data["train"]
        locks = {"test": HASH}
        ref = reference(data)
        replies = {key: data["replies"][key] for key in export.ARMS}
        payload = export.package("late", locks, old, ref, replies)
        self.assertEqual(set(payload), set(export.RELEASE["private_fields"]))
        evidence = (locks, {}, ref, old, {}, {})
        with (
            patch.object(export, "upstream", return_value=evidence) as upstream,
            patch.object(audit, "unmask", return_value={}),
            patch.object(export, "EXPORT") as private,
        ):
            raw = original.canonical(payload).encode()
            private.read_bytes.return_value = raw
            with self.assertRaises(original.AuditError):
                audit.release("late", HASH)
            upstream.assert_not_called()
            released = audit.release("late", original.sha(raw))
            self.assertEqual(released[0], data)
            for mutation in ({"extra": True}, {"locks": locks | {"panel": HASH}}):
                raw = original.canonical(payload | mutation).encode()
                private.read_bytes.return_value = raw
                with self.assertRaises(original.AuditError):
                    audit.release("late", original.sha(raw))


class ScaleReviewTests(unittest.TestCase):
    def test_canonical_reuse_deduplication_and_mask(self):
        data, previous, grades, _ = fixture()
        novel, carried = audit.partition(data, previous)
        self.assertEqual(carried, previous)
        self.assertEqual(len(novel), 7)
        ballots = {}
        for i, phase in enumerate(original.PHASES):
            rows = audit.mask(novel, phase)
            shown = list(original.display(rows))
            self.assertEqual(sum(x["reply"] == "new 1" for x in shown), 1)
            for item in shown:
                self.assertEqual(set(item), {"id", "history", "script_text", "reply"})
            for key in ("cremad_", "prior", "limited", "shuffled", "stop", "constant"):
                self.assertNotIn(key, str(shown))
            ballots[phase] = {ident: grades[key][i] for ident, key in rows.items()}
        self.assertEqual(audit.combine(novel, carried, ballots), grades)
        data["replies"]["timing"]["texts"][:3] = ["prior 0 ", "Prior 0", "prior 0."]
        data["replies"]["timing"]["texts"][3] = "prior 0"
        changed, _ = audit.partition(data, previous)
        self.assertEqual(len(changed), len(novel) + 3)
        with (
            patch.object(audit, "fingerprint", return_value=HASH),
            self.assertRaises(original.AuditError),
        ):
            audit.partition(data, previous)

    def test_blind_recurrence_does_not_count_repeated_arms_or_same_context(self):
        _, _, grades, _ = fixture()
        first = audit.failures(grades)
        self.assertNotIn("event_or_false_premise", first["shortlist"])
        self.assertEqual(first["categories"]["event_or_false_premise"]["distinct"], 2)
        self.assertEqual(first["categories"]["flagged_question"]["distinct"], 1)
        self.assertEqual(first["categories"]["possible_overread"]["contexts"], 1)
        grades[("[]", "different", "novel")] = ("QF", "PPPPP")
        result = audit.failures(grades)
        self.assertIn("event_or_false_premise", result["shortlist"])
        self.assertIn("flagged_question", result["shortlist"])
        self.assertEqual(result, audit.failures(dict(reversed(grades.items()))))
        self.assertNotIn("different", original.canonical(result))

    def test_all_reused_needs_no_new_judgments(self):
        data, previous, _, _ = fixture()
        data["replies"] = {k: data["replies"]["paired_08"] for k in data["replies"]}
        novel, carried = audit.partition(data, previous)
        self.assertEqual(novel, [])
        self.assertEqual(len(carried), 6)
        self.assertEqual(audit.combine(novel, carried, {"content": {}, "affect": {}}), carried)

    def test_lexical_counts_only_bound_disagreement(self):
        data, _, _, _ = fixture()
        locked = reference(data)
        locked["arms"]["paired"]["primary"]["free"] = 3
        arm = {"primary": {"n": 4, "supported": 2}, "expressive": {"n": 2, "supported": 0}}
        summary = metrics.reference_counts(locked, {"paired": arm})["paired"]
        self.assertEqual(summary["primary"]["free_without_support_bounds"], [1, 2])

    def test_independent_scoring_exposure_and_support(self):
        data, previous, grades, baseline = fixture()
        prior = set(map(original.fingerprint, previous))
        result = metrics.score(data, grades, prior, baseline, reference(data), draws=20)
        self.assertEqual(result["logical_outputs"], 30)
        self.assertEqual(result["coverage"]["paired"]["prior"], 2)
        self.assertEqual(result["coverage"]["text"]["duplicates_beyond_first"], 4)
        self.assertEqual(result["coverage"]["timing"]["screened"], 2)
        self.assertEqual(result["coverage"]["paired_08"]["prior"], 6)
        self.assertEqual(result["arms"]["paired_08"], baseline)
        self.assertEqual(result["arms"]["paired"]["primary"]["signed"], 4)
        self.assertEqual(result["arms"]["shuffled"]["primary"]["reversed"], 2)
        self.assertEqual(result["arms"]["text"]["primary"]["signed"], 0)
        timing = result["independent_recount"]["timing"]["unique"]
        self.assertEqual((timing["n"], timing["limited"], timing["unknown_content"]), (6, 1, 2))
        risks = timing["flagged_question"], timing["other_fact"], timing["cause"]
        self.assertEqual(risks, (1, 2, 1))
        effect = result["comparisons"]["paired_vs_shuffled"]["primary"]["signed"]
        self.assertEqual((effect["delta"], effect["higher"], effect["equal"]), (1, 2, 2))
        for contrast in result["comparisons"].values():
            strata = list(contrast["exposure"].values())
            self.assertEqual(sum(row["n"] for row in strata), 4)
            differences = sum(row["signed_difference_sum"] for row in strata)
            self.assertEqual(differences, 4 * contrast["primary"]["signed"]["delta"])
        for word in ("context 0", "prior 0", "new 1", "line 0", "example 1"):
            self.assertNotIn(word, original.canonical(result))
        data["replies"]["paired_08"]["limited"][0] = True
        with self.assertRaises(original.AuditError):
            metrics.score(data, grades, prior, baseline, reference(data), draws=20)

    def test_independent_recount_catches_bad_frozen_sign_and_unknown_foil(self):
        data, _, grades, _ = fixture()
        panel, output = data["test"], data["replies"]["paired"]
        grades[original.display_key(panel["clips"][1], "new 1")] = ("U0", "?TPPP")
        rows = metrics.independent_rows(panel, output, grades)
        self.assertTrue(rows["primary"][0]["both_usable"])
        self.assertEqual(rows["primary"][0]["signed"], 0)
        answers = list(frozen.responses(panel["clips"], output, grades, set(), set()))
        groups, summary = frozen.summarize(panel, answers)
        rows["primary"][1]["signed"] *= -1
        with self.assertRaisesRegex(original.AuditError, "case disagreement"):
            metrics.verify_rows({"primary": rows["primary"]}, groups, summary)

    def test_cli_requires_committed_passes_inventory_and_reproducible_score(self):
        data, previous, grades, baseline = fixture()
        evidence = (data, BINDING, previous, baseline, reference(data))
        novel, _ = audit.partition(data, previous)
        receipts = {}

        def run(*args, codes=""):
            argv = ["audit", "--branch", "late", "--sha256", HASH, *args]
            with patch.object(sys, "argv", argv), patch.object(sys, "stdin", io.StringIO(codes)):
                with redirect_stdout(io.StringIO()) as out:
                    audit.main()
                return out.getvalue()

        def save(name, value):
            self.assertNotIn(name, receipts)
            receipts[name] = original.canonical(value).encode()

        with (
            patch.object(audit, "release", return_value=evidence),
            patch.object(audit, "save", side_effect=save),
            patch.object(audit.original, "committed", side_effect=lambda path: receipts[path.stem]),
            patch.object(audit, "score", side_effect=lambda *a: metrics.score(*a, draws=20)),
        ):
            with self.assertRaises(KeyError):
                run("view", "affect")
            for i, phase in enumerate(original.PHASES):
                rows = audit.mask(novel, phase)
                self.assertEqual(len(run("view", phase).splitlines()), len(rows) + 1)
                codes = " ".join(f"{ident}:{grades[key][i]}" for ident, key in rows.items())
                run("seal", phase, codes=codes)
            with self.assertRaises(KeyError):
                run("score")
            run("inventory")
            run("score")
            self.assertIn(original.sha(receipts["score"]), run("verify"))
            receipts["inventory"] = b"{}"
            with self.assertRaises(original.AuditError):
                run("verify")
