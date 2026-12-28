import copy
import json
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from scripts import policy_reply_lora as review
from scripts import policy_reply_lora_export as export
from scripts import policy_reply_lora_metrics as metrics
from scripts import policy_reply_scale as prior
from scripts import policy_reply_score as frozen
from scripts.policy_reply_mask import (
    LABELS,
    PLAN,
    AuditError,
    display,
    display_key,
    fingerprint,
    sha,
    validate_panel,
)


def fixture():
    clips, pairs, expressive = [], [], []
    for group, width in enumerate([3] * 12 + [2] * 8 + [1] * 19):
        start = len(clips)
        script = group // 18
        for i in range(width + 1):
            clips.append({
                "script_id": "cremad_" + ("AAA", "BBB", "CCC")[script],
                "speaker": f"cremad_{1000 + group % 18}",
                "history": [{"role": "user", "content": f"synthetic history {script}"}],
                "script_text": f"synthetic words {script}",
                "delivery": LABELS[i],
            })
        indices = range(start + 1, len(clips))
        pairs.extend([start, j] for j in indices)
        expressive.extend(map(list, combinations(indices, 2)))
    panel = {"clips": clips, "pairs": pairs, "expressive_pairs": expressive}
    validate_panel(panel, PLAN["cohort"]["test"])
    replies, grades, old, reference = {}, {}, {}, {}
    for name in metrics.ARMS:
        texts = []
        for clip in clips:
            label = LABELS.index(clip["delivery"])
            if name in ("paired", "shuffled"):
                text = f"synthetic {name} {label}"
                fits = "".join(
                    "T" if (i == label) == (name == "paired") else "P"
                    for i in range(len(LABELS))
                )
            else:
                text = "fixed"
                fits = "PPPPP"
            key = display_key(clip, text)
            grades[key] = ("U0", fits)
            if name in export.FROZEN:
                old[key] = grades[key]
            texts.append(text)
        replies[name] = {"texts": texts, "limited": [False] * len(clips)}
        reference[name] = {
            "unique": {"at_limit": 0},
            **{
                group: {
                    "pairs": len(panel[field]), "both": 0, "free": 0, "free_opposite": 0,
                    "same": sum(texts[i] == texts[j] for i, j in panel[field]),
                }
                for group, field in (("primary", "pairs"), ("expressive", "expressive_pairs"))
            },
        }
    baseline = {}
    for arm in export.FROZEN:
        answers = list(frozen.responses(clips, replies[arm], old, set(), set()))
        baseline[arm] = frozen.summarize(panel, answers)[1]
    training = sorted(f"train {i}" for i in range(PLAN["cohort"]["train"]["replies"]))
    data = {"test": panel, "replies": replies, "train": training}
    return data, grades, old, baseline, {"arms": reference}


def split(data):
    base = data | {"replies": {k: data["replies"][k] for k in export.FROZEN}}
    new = {k: data["replies"][k] for k in export.ARMS}
    return base, new


class TestLoraBallots(unittest.TestCase):
    def test_mask_deduplication_reuse_and_screen(self):
        data, grades, old, _, _ = fixture()
        text = data["replies"]["text"]["texts"]
        text[0:4] = ["", "<|end|>", "Fixed", "fixed "]
        novel, carried = prior.partition(data, old)
        self.assertEqual(carried, old)
        self.assertEqual(len(novel), len(grades) - len(old) + 2)
        self.assertEqual({k[2] for k in novel if k not in grades}, {"Fixed", "fixed "})
        self.assertFalse(set(novel) & carried.keys())
        displayed = list(display(review.mask(novel, "content")))
        visible = set(review.RULES["review"]["visible"])
        self.assertTrue(all(set(row) == visible for row in displayed))

    def test_hidden_repeats_are_balanced_and_separately_permuted(self):
        keys = [("[]", "w", str(i)) for i in range(93)]
        masks = [review.mask(keys, phase) for phase in ("content", "affect")]
        self.assertNotEqual(list(masks[0].values()), list(masks[1].values()))
        self.assertEqual(masks[0], review.mask(keys[::-1], "content"))
        for rows in masks:
            self.assertEqual(Counter(Counter(rows.values()).values()), {1: 43, 2: 50})
            for key in keys:
                indices = [i for i, value in enumerate(rows.values()) if value == key]
                if len(indices) == 2:
                    self.assertGreaterEqual(indices[-1] - indices[0], 45)

    def test_first_occurrence_authoritative_and_uncertainty_retained(self):
        key = ("[]", "x", "r")
        codes = {
            "content": {"C0001": "Q?", "C0002": "U0"},
            "affect": {"A0001": "TPO?M", "A0002": "TPOPM"},
        }
        grades, agreement = review.combine([key], {}, codes)
        self.assertEqual(grades[key], ("Q?", "TPO?M"))
        self.assertEqual(agreement["content"]["same_code"], 0)
        self.assertEqual(agreement["content"]["field_transitions"]["fact"], {"?0": 1})
        self.assertEqual(agreement["affect"]["field_transitions"]["angry"], {"?P": 1})
        self.assertEqual(agreement["affect"]["unknown"], 1)
        with self.assertRaises(AuditError):
            review.combine([key], grades, codes)

    def test_entirely_carried_pool_needs_no_displays(self):
        grades, agreement = review.combine([], {}, {"content": {}, "affect": {}})
        self.assertEqual(grades, {})
        self.assertEqual(agreement["content"]["repeated"], 0)

    def test_reject_bad_ballots_and_mask_drift(self):
        key = ("[]", "w", "r")
        with self.assertRaises(AuditError):
            review.mask([key, key], "content")
        rows = review.mask([key], "affect")
        for codes in (
            {"A0001": "PPPPP"},
            {"A0002": "PPPPP", "A0001": "PPPPP"},
            {"A0001": "TTTTT", "A0002": "PPPPP"},
            {"A0001": "PPPPP", "A0002": "T"},
        ):
            with self.assertRaises(AuditError):
                review.unmask(rows, "affect", codes)

    def test_only_original_and_scale_union_may_supply_reused_tuples(self):
        data, _, old, _, _ = fixture()
        earlier = ("[]", "synthetic", "old")
        all_old = {earlier: ("G0", "PPPPP")}
        grades = old | all_old
        base, _ = split(data)
        previous = {
            "replies": {name: base["replies"][key] for key, name in export.FROZEN.items()},
            "test": base["test"], "train": base["train"],
        }
        novel, _ = prior.partition(previous, all_old)
        ballots = {
            phase: {i: old[key][j] for i, key in prior.mask(novel, phase).items()}
            for j, phase in enumerate(("content", "affect"))
        }
        pre = {"branch": "late"}
        inv = json.dumps({"binding": pre, **prior.failures(old)}).encode()
        receipt = {
            "binding": pre | {"inventory": sha(inv)},
            "arms": {key: {} for key in export.FROZEN.values()},
        }
        with (
            patch.object(prior, "release", return_value=(previous, {}, all_old, {}, receipt)),
            patch.object(prior, "joined", return_value=(dict(pre), ballots)),
            patch.object(
                export.original, "committed", side_effect=[inv, json.dumps(receipt).encode()],
            ),
        ):
            result = export.prior_ballots("late", "a" * 64)
        self.assertEqual(result[1], grades)
        self.assertEqual(result[0]["replies"], base["replies"])


class TestLoraBindings(unittest.TestCase):
    def test_projection_checks_all_arms_caps_and_lexical_invariants(self):
        data, _, _, _, reference = fixture()
        base, new = split(data)
        payload = export.package("late", {}, base, reference, new)
        self.assertEqual(set(payload), set(export.RELEASE["keys"]))
        self.assertEqual(set(payload["replies"]), set(export.ARMS))
        for change in ("missing", "extra", "type", "limit", "text", "same", "prompt", "size"):
            bad = copy.deepcopy(new)
            if change == "missing":
                del bad["timing"]
            elif change == "extra":
                bad["frozen_text"] = new["text"]
            elif change == "type":
                bad["paired"]["limited"][0] = 0
            elif change == "limit":
                bad["disabled"]["limited"][0] = True
            elif change == "text":
                bad["plain_tuned_timing"]["texts"][0] += "."
            elif change == "same":
                bad["paired"]["texts"][1] = bad["paired"]["texts"][0]
            elif change == "prompt":
                bad["plain_tuned_shuffle"]["prompt"] = []
            else:
                bad["constant"]["texts"].pop()
            with self.subTest(change=change), self.assertRaises(AuditError):
                export.package("late", {}, base, reference, bad)

    def test_only_released_canonical_export_with_original_binding(self):
        data, _, old, baseline, reference = fixture()
        base, new = split(data)
        locks = {"test": "a" * 64, "prior_export": "b" * 64}
        payload = export.package("late", locks, base, reference, new)
        raw = (export.canonical(payload) + "\n").encode()
        upstream = locks, {}, reference, base, old, baseline
        with (
            patch.object(Path, "read_bytes", return_value=raw) as read,
            patch.object(export, "upstream", return_value=upstream) as lookup,
        ):
            with self.assertRaises(AuditError):
                review.release("late", "0" * 64)
            with self.assertRaises(AuditError):
                review.release("scale", sha(raw))
            lookup.assert_not_called()
            self.assertEqual(review.release("late", sha(raw))[0], data)
            altered = copy.deepcopy(payload)
            altered["locks"]["test"] = "e" * 64
            changed = (export.canonical(altered) + "\n").encode()
            read.return_value = changed
            with self.assertRaises(AuditError):
                review.release("late", sha(changed))

    def test_prediction_reference_and_wiring_must_all_match(self):
        plan = {"arms": list(export.ARMS[:3]), "controls": list(export.ARMS[3:])}
        locks = {key: "a" * 64 for key in (*export.LOCKS, "inputs", "predictions", "reference")}
        files = {key + ".npz" for key in export.ARMS}
        files.update(key + suffix for key in plan["arms"] for suffix in (".pt", "_dev.npy"))
        record = {
            "job": "b" * 32, "study": "large", "design": locks["design"], "plan": locks["design"],
            "source": "c" * 64, "inputs": locks["inputs"], "outputs": {k: "d" * 64 for k in files},
            "arms": {key: {} for key in plan["arms"]}, "wiring": {"legacy_exact": True},
            "seconds": 5, "load_seconds": 2,
        }
        score = {
            **{key: locks[key] for key in export.LOCKS},
            "lock": locks["predictions"], "reference": locks["reference"],
            "gate": {
                "promote": False, "exploratory": True, "elapsed_seconds": 5,
                "legacy_wiring_exact": True,
            },
            "arms": {name: {} for name in (*export.ARMS, "base_paired")},
        }
        export.check_record("late", record, score, locks, plan, {})
        for key in (*export.LOCKS, "reference", "lock"):
            with self.subTest(key=key), self.assertRaises(AuditError):
                export.check_record("late", record, score | {key: "e" * 64}, locks, plan, {})
        with self.assertRaises(AuditError):
            export.check_record("late", record, score, locks, plan, {"x": 0})
        with self.assertRaises(AuditError):
            export.check_record("scale", record, score, locks, plan, {})
        del record["outputs"]["constant.npz"]
        with self.assertRaises(AuditError):
            export.check_record("late", record, score, locks, plan, {})


class TestLoraRecount(unittest.TestCase):
    def test_full_synthetic_panel_and_reversals(self):
        data, grades, old, baseline, reference = fixture()
        carried = {fingerprint(key) for key in old}
        with (
            patch.dict(metrics.ANALYSIS["pointwise_actor_bootstrap"], draws=12),
            patch.dict(frozen.PANEL, draws=12),
        ):
            result = metrics.score(data, grades, carried, baseline, reference)
        self.assertEqual(result["logical_outputs"], 1320)
        self.assertEqual(result["arms"]["paired"]["primary"]["supported"], 71)
        self.assertEqual(result["arms"]["shuffled"]["primary"]["reversed"], 71)
        comparison = result["comparisons"]["paired_vs_shuffled"]
        self.assertEqual(comparison["primary"]["signed"]["delta"], 2)
        self.assertEqual(comparison["expressive"]["signed"]["higher"], 44)
        self.assertEqual(comparison["exposure"]["all_novel"]["signed_difference_sum"], 142)
        self.assertEqual(len(comparison["without_script"]), 3)
        matched = result["comparisons"]["paired_vs_frozen_paired"]
        self.assertEqual(matched["exposure"]["any_prior"]["n"], 71)
        self.assertEqual(matched["primary"]["signed"]["delta"], 1)
        self.assertEqual(result["independent_recount"]["text"]["primary"]["signed"], 0)
        self.assertEqual(
            len(result["comparisons"]), sum(map(len, metrics.ANALYSIS["contrasts"].values())),
        )

    def test_per_occurrence_limits_and_unknowns(self):
        data, grades, old, baseline, _ = fixture()
        data["replies"]["paired"]["limited"][0] = True
        data["replies"]["paired"]["texts"][1] = ""
        data["replies"]["paired"]["texts"][2] = "<|end|>"
        key = display_key(data["test"]["clips"][3], data["replies"]["paired"]["texts"][3])
        grades[key] = ("QF", "PPPPP")
        carried = {fingerprint(key) for key in old}
        *_, report = metrics.compile_arms(
            data["test"], data["replies"], grades, carried, baseline, data["train"],
        )
        current = report["arms"]["paired"]
        self.assertEqual(current["primary"]["n"], 71)
        self.assertEqual(current["primary"]["limited"], 3)
        self.assertEqual(current["unique"]["unknown_content"], 2)
        self.assertEqual(current["unique"]["limited"], 1)
        self.assertEqual(current["unique"]["flagged_question"], 12)
        self.assertEqual(report["coverage"]["paired"]["screened"], 2)

    def test_prior_drift_is_fatal(self):
        data, grades, old, baseline, _ = fixture()
        baseline["frozen_timing"]["primary"]["signed"] = 1
        with self.assertRaisesRegex(AuditError, "Frozen grade drift"):
            metrics.compile_arms(
                data["test"], data["replies"], grades, {fingerprint(key) for key in old},
                baseline, data["train"],
            )
