import copy
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import policy_reply_score as frozen
from scripts import policy_reply_small as review
from scripts import policy_reply_small_export as export
from scripts import policy_reply_small_metrics as metrics
from scripts.policy_reply_mask import AuditError, display_key, fingerprint, parse, sha
from tests.test_policy_reply_lora import fixture as inherited_fixture

NONCE = "c" * 64
PINS = {"synthetic": "f" * 64}


def fixture():
    data, grades, carried, original, reference = inherited_fixture()
    replies = {k: data["replies"][k] for k in export.ARMS}
    raw = {k: reference["arms"][k] for k in export.ARMS}
    raw[export.BASE] = reference["arms"]["frozen_paired"]
    base = data | {"replies": {export.BASE: data["replies"]["frozen_paired"]}}
    locks = {"test": "a" * 64, "prior_export": "b" * 64}
    evidence = (
        locks, {}, {"arms": raw}, base, carried,
        dict.fromkeys(carried, "original"), original["frozen_paired"],
    )
    reveal, merged = export.package(replies, NONCE, evidence)
    novel, prior = review.prior.partition(merged, carried)
    packets = review.packets(reveal, novel, prior, PINS)
    return packets, grades, evidence, merged


def reduced_bootstrap():
    stack = ExitStack()
    stack.enter_context(patch.dict(metrics.ANALYSIS["pointwise_actor_bootstrap"], draws=10))
    stack.enter_context(patch.dict(frozen.PANEL, draws=10))
    return stack


def codes_for(rows, grades, phase):
    field = review.PHASES.index(phase)
    return {ident: grades[key][field] for ident, key in rows.items()}


class TestSmallMask(unittest.TestCase):
    def test_hidden_repeat_spacing_and_independent_deterministic_permutations(self):
        pool = [("[]", "topic", str(i)) for i in range(87)]
        rows = review.mask(pool, "content", NONCE)
        self.assertEqual(rows, review.mask(pool[::-1], "content", NONCE))
        for phase, salt in (("affect", NONCE), ("content", "a" * 64)):
            other = review.mask(pool, phase, salt)
            self.assertNotEqual(list(rows.values()), list(other.values()))
            self.assertNotEqual(Counter(rows.values()), Counter(other.values()))
        self.assertEqual(Counter(Counter(rows.values()).values()), {1: 37, 2: 50})
        for key in pool:
            pos = [i for i, seen in enumerate(rows.values()) if key == seen]
            if len(pos) == 2:
                self.assertGreaterEqual(pos[1] - pos[0], len(pool) // 2 - 1)
        with self.assertRaises(AuditError):
            review.mask(pool + pool[:1], "content", NONCE)

    def test_first_is_authoritative_even_when_unknown(self):
        key = ("[]", "topic", "reply")
        for phase, first, repeat in (("content", "Q?", "U0"), ("affect", "?PPPO", "TPPPP")):
            rows = review.mask([key], phase, NONCE)
            codes = dict(zip(rows, [first, repeat], strict=True))
            grades, agreement = review.checked_codes(rows, phase, dict(reversed(codes.items())))
            self.assertEqual(grades[key], first)
            self.assertEqual(agreement["same_code"], 0)
            self.assertEqual(agreement["unknown"], 1)
            self.assertEqual(agreement["repeated"], 1)
            self.assertEqual(review.checked_codes({}, phase, {})[0], {})
            with self.assertRaises(AuditError):
                review.checked_codes(rows, phase, {})

    def test_exact_reuse_screening_and_context_isolation(self):
        _, _, evidence, data = fixture()
        before = evidence[4]
        texts = data["replies"]["paired"]["texts"]
        texts[:6] = ["fixed", "Fixed", "fixed ", "fixed.", "<|end|>", ""]
        novel, carried = review.prior.partition(data, before)
        self.assertEqual(carried, before)
        key = next(iter(before))
        for edit in ("Fixed", "fixed ", "fixed."):
            self.assertIn(edit, {k[-1] for k in novel})
        self.assertFalse(any(k[-1] in ("<|end|>", "", "fixed") for k in novel))
        self.assertEqual(len({k[:2] for k in carried}), 3)
        self.assertNotIn((key[0], key[1] + "!", key[2]), carried)
        with self.assertRaises(AuditError):
            review.diagnostic([review.anonymous(key, before[key])], before)

    def test_arm_free_views_reject_identity_or_metadata_injection(self):
        packets, _, _, _ = fixture()
        for phase in review.PHASES:
            packet, n = packets[phase], packets["receipt"]["novel"]
            rows = review.rows_for(packet, phase, n)
            self.assertEqual(len(set(rows.values())), n)
            visible = {"history", "script_text", "reply", "id"}
            self.assertTrue(all(set(row) == visible for row in packet))
            for extra in ("arm", "actor", "exposure", "limited", "target", "delivery"):
                with self.subTest(extra=extra), self.assertRaises(AuditError):
                    review.rows_for([packet[0] | {extra: 1}, *packet[1:]], phase, n)
            with self.assertRaises(AuditError):
                review.rows_for([packet[0], *packet], phase, n)
            with self.assertRaises(AuditError):
                review.rows_for(packet[:-1], phase, n)

    def test_zero_novel_records_need_no_reviews_or_rerating(self):
        packet, grades, _, _ = fixture()
        carried = review.packets(packet["reveal"], [], grades, PINS)
        for phase in review.PHASES:
            self.assertEqual(review.rows_for(carried[phase], phase, 0), {})
        self.assertEqual(len(carried["carried"]), len(grades))
        self.assertEqual(review.diagnostic(carried["carried"], {})["unique_graded"], len(grades))

    def test_bad_repeated_identities_are_rejected_before_display(self):
        packet, _, _, _ = fixture()
        rows = packet["content"]
        changed = copy.deepcopy(rows)
        first = rows[0]
        other = next(i for i, row in enumerate(rows) if row["reply"] != first["reply"])
        changed[other] = first | {"id": rows[other]["id"]}
        with self.assertRaises(AuditError):
            review.rows_for(changed, "content", packet["receipt"]["novel"])

    def test_blind_inventory_counts_distinct_contexts_without_text_or_keys(self):
        grades = {
            ("[1]", "same", "a"): ("QC", "POPPP"),
            ("[1]", "same", "b"): ("QF", "POMPP"),
            ("[2]", "same", "c"): ("GB", "PPPPP"),
        }
        key = next(iter(grades))
        record = review.anonymous(key, grades.pop(key))
        inventory = review.diagnostic([record], grades)
        self.assertEqual(inventory["unique_graded"], 3)
        self.assertEqual(inventory["categories"]["invented_cause"], {"distinct": 2, "contexts": 2})
        flagged = inventory["categories"]["flagged_question"]
        self.assertEqual(flagged, {"distinct": 2, "contexts": 1})
        self.assertNotIn("same", str(inventory))
        self.assertNotIn(fingerprint(key), str(inventory))


class TestSmallBindings(unittest.TestCase):
    def test_small_reference_is_original_mechanism_only(self):
        plan = {
            "studies": {"small": {"base": "reply_mechanism_predictions.json", "timeout": 20}},
            "arms": list(export.ARMS[:3]), "controls": list(export.ARMS[3:]),
        }
        lock_names = (*export.ancestor.LOCKS, "inputs", "predictions", "reference")
        locks = {k: fingerprint(k) for k in lock_names}
        files = {arm + ".npz" for arm in export.ARMS}
        files.update(key + suffix for key in plan["arms"] for suffix in (".pt", "_dev.npy"))
        record = {
            "study": "small", "design": locks["design"], "plan": locks["design"],
            "inputs": locks["inputs"], "job": "a" * 32, "source": "b" * 64,
            "arms": {k: {} for k in plan["arms"]}, "outputs": {k: fingerprint(k) for k in files},
            "wiring": {"legacy_exact": False}, "seconds": 5, "load_seconds": 2,
        }
        reference = {
            **{k: locks[k] for k in export.ancestor.LOCKS},
            "reference": locks["reference"], "lock": locks["predictions"],
            "arms": {k: {} for k in metrics.ARMS},
            "gate": {
                "legacy_wiring_exact": False, "promote": False, "exploratory": True,
                "elapsed_seconds": 5, "within_original_time": True,
            },
        }
        export.check_record(record, reference, locks, plan, {})
        for key in (*export.ancestor.LOCKS, "reference", "lock"):
            with self.subTest(key=key), self.assertRaises(AuditError):
                export.check_record(record, reference | {key: NONCE}, locks, plan, {})
        with self.assertRaises(AuditError):
            export.check_record(record | {"study": "large"}, reference, locks, plan, {})
        with self.assertRaises(AuditError):
            export.check_record(record, reference, locks, plan, {"different": 1})
        reference["gate"]["exploratory"] = False
        with self.assertRaises(AuditError):
            export.check_record(record, reference, locks, plan, {})

    def test_reject_wrong_controls_caps_and_invariants(self):
        packets, _, evidence, _ = fixture()
        replies = packets["reveal"]["replies"]
        for failure in ("missing", "extra", "short", "limit", "flag", "text", "prompt", "same"):
            changed = copy.deepcopy(replies)
            if failure == "missing":
                del changed["constant"]
            elif failure == "extra":
                changed["base_paired"] = changed["disabled"]
            elif failure == "short":
                changed["disabled"]["texts"].pop()
            elif failure == "limit":
                changed["paired"]["limited"][1] = True
            elif failure == "flag":
                changed["paired"]["limited"][1] = 0
            elif failure == "text":
                changed["plain_tuned_shuffle"]["texts"][1] += "."
            elif failure == "prompt":
                changed["text"]["prompt"] = ""
            else:
                changed["paired"]["texts"][0] = changed["paired"]["texts"][1]
            with self.subTest(failure=failure), self.assertRaises(AuditError):
                export.package(changed, NONCE, evidence)

    def test_changed_digests_and_extra_fields_fail_replay(self):
        packets, _, evidence, data = fixture()
        reveal = packets["reveal"]
        with patch.object(export, "upstream", return_value=evidence):
            self.assertEqual(export.replay(reveal)[0], data)
            with self.assertRaises(AuditError):
                export.replay(reveal | {"locks": reveal["locks"] | {"test": NONCE}})
            with self.assertRaises(AuditError):
                export.replay(reveal | {"prompt": ""})
        with patch.object(review, "verified_file") as read, self.assertRaises(AuditError):
            review.after_seal(packets["receipt"], "a" * 64, {}, [])
        read.assert_not_called()

    def test_prior_provenance_from_all_three_frozen_grade_sets(self):
        _, grades, _, data = fixture()
        keys = list(grades)
        first = {keys[0]: grades[keys[0]]}
        earlier = first | {keys[1]: grades[keys[1]]}
        novel, carried = review.prior.partition(data, earlier)
        large = review.large
        ballots = {p: codes_for(large.mask(novel, p), grades, p) for p in review.PHASES}
        current, agreement = large.combine(novel, carried, ballots)
        binding = {"locks": {"inputs": "synthetic"}}
        inventory = review.encoded({
            "binding": binding, "agreement": agreement, "distinct_prior": len(carried),
            "distinct_new": len(novel), **review.prior.failures(current),
        })
        summary = review.encoded({"binding": binding | {"inventory": sha(inventory)}})
        original = {"export": "initial", "locks": {"mechanism": "original-mechanism"}}
        old = review.encoded({"binding": original, "arms": {"paired": {}}})
        initial = data | {"replies": {"paired": data["replies"][export.BASE]}}
        raw = review.encoded({"branch": "late"})
        with (
            patch.object(Path, "read_bytes", return_value=raw),
            patch.object(large, "release", return_value=(data, {}, earlier, {}, {})),
            patch.object(large, "joined", side_effect=lambda *_: (copy.deepcopy(binding), ballots)),
            patch.object(export.original, "committed", side_effect=[inventory, summary, old] * 2),
            patch.object(export.original, "release", return_value=(initial, original)),
            patch.object(export.original, "joined", return_value=(original, {})),
            patch.object(export, "unmask", return_value=first),
        ):
            base, previous, origins, _, locks = export.prior_ballots(sha(raw))
            self.assertEqual(previous, grades)
            self.assertEqual(origins[keys[0]], "original")
            self.assertEqual(origins[keys[1]], "scale")
            self.assertEqual(origins[keys[2]], "large")
            self.assertEqual(base["replies"][export.BASE], initial["replies"]["paired"])
            self.assertEqual(locks["reference"], "original-mechanism")
            first[keys[0]] = ("??", "?????")
            with self.assertRaises(AuditError):
                export.prior_ballots(sha(raw))


class TestSmallScore(unittest.TestCase):
    def test_full_matched_synthetic_reversals_and_strata(self):
        _, grades, evidence, data = fixture()
        with reduced_bootstrap():
            report = metrics.score(data, grades, *evidence[5:])
        self.assertEqual(report["logical_outputs"], 990)
        self.assertEqual(len(report["comparisons"]), 8)
        self.assertTrue(all(c["n"] == 110 for c in report["coverage"].values()))
        self.assertEqual(report["coverage"]["base_paired"]["grading_source"]["original"], 110)
        paired = report["arms"]["paired"]
        self.assertEqual(paired["primary"]["supported"], 71)
        self.assertEqual(paired["expressive"]["supported"], 44)
        self.assertEqual(paired["primary"]["signed_without_templates"], 0)
        self.assertEqual(paired["unique"]["usable"], 110)
        self.assertEqual(paired["unique"]["appropriate"], 110)
        self.assertEqual(len(paired["strata"]["actor"]), 18)
        self.assertEqual(len(paired["strata"]["script"]), 3)
        for rows in paired["strata"].values():
            for group, n in (("unique", 110), ("primary", 71), ("expressive", 44)):
                self.assertEqual(sum(row[group]["n"] for row in rows.values()), n)
        comparison = report["comparisons"]["paired_vs_shuffled"]
        self.assertEqual(comparison["primary"]["signed"]["delta"], 2)
        self.assertEqual(comparison["expressive"]["signed"]["higher"], 44)
        self.assertEqual(comparison["exposure"]["all_novel"]["signed_difference_sum"], 142)
        self.assertEqual(len(comparison["without_script"]), 3)
        base = report["comparisons"]["paired_vs_base_paired"]
        self.assertEqual(base["exposure"]["any_prior"]["n"], 71)
        self.assertEqual(base["primary"]["signed"]["delta"], 1)
        self.assertNotIn("locked_reference_counts", report)
        self.assertNotIn("synthetic", str(report))
        self.assertNotIn("reply", str(report))

    def test_unknown_capped_overread_and_factual_harm_keep_denominators(self):
        _, grades, evidence, data = fixture()
        out = data["replies"]["paired"]
        out["limited"][0] = True
        out["texts"][1:3] = ["", "<|end|>"]
        flagged = display_key(data["test"]["clips"][3], out["texts"][3])
        grades[flagged] = ("QF", "OOOOM")
        with reduced_bootstrap():
            report = metrics.score(data, grades, *evidence[5:])
        arm = report["arms"]["paired"]
        self.assertEqual(arm["primary"]["n"], 71)
        self.assertEqual(arm["primary"]["limited"], 3)
        self.assertEqual(arm["unique"]["unknown_content"], 2)
        self.assertEqual(arm["unique"]["limited"], 1)
        self.assertEqual(arm["unique"]["overread"], 12)
        self.assertEqual(arm["unique"]["flagged_question"], 12)
        self.assertEqual(arm["unique"]["appropriate"], 96)
        self.assertEqual(arm["unique"]["usable"], 95)
        self.assertEqual(report["coverage"]["paired"]["screened"], 2)
        unique = report["comparisons"]["paired_vs_base_paired"]["unique"]
        self.assertEqual(unique["any_fact"]["higher"], 12)

    def test_collision_sensitivity_preserves_all_pair_denominators(self):
        _, grades, _, data = fixture()
        output = data["replies"]["paired"]
        training = [output["texts"][0]]
        train = {frozen.words(training[0])}
        _, _, summary, _ = metrics.arm_rows(data["test"], output, grades, training, train, set())
        self.assertEqual(summary["primary"]["signed"], 71)
        self.assertEqual(summary["primary"]["signed_without_collision"], 0)
        self.assertEqual(summary["expressive"]["signed_without_collision"], 44)

    def test_baseline_and_panel_drift_are_fatal(self):
        _, grades, evidence, data = fixture()
        prior, baseline = evidence[5:]
        with reduced_bootstrap(), self.assertRaisesRegex(AuditError, "original paired"):
            metrics.score(data, grades, prior, {})
        with self.assertRaisesRegex(AuditError, "original grades"):
            metrics.coverage(data["test"], data["replies"], dict.fromkeys(prior, "large"))
        data["test"]["pairs"][0][1] = data["test"]["pairs"][1][1]
        with self.assertRaises(AuditError):
            metrics.score(data, grades, prior, baseline)


class TestSmallIsolation(unittest.TestCase):
    def setUp(self):
        patches = self.enterContext(ExitStack())
        root = Path(patches.enter_context(tempfile.TemporaryDirectory()))
        self.records = root / "synthetic"
        self.records.mkdir()
        self.output = root / "masks"
        patches.enter_context(patch.object(review, "ROOT", self.output))
        patches.enter_context(patch.object(review, "DIRECTORY", self.records))
        patches.enter_context(patch.object(review, "sources", return_value=PINS))
        archive = patch.object(review.original, "committed", side_effect=self.committed)
        patches.enter_context(archive)
        packets, self.grades, evidence, _ = fixture()
        upstream = patch.object(export, "upstream", return_value=evidence)
        self.upstream = patches.enter_context(upstream)
        self.release = export.publish(packets)
        self.packets = packets
        self.reveal = self.release["withhold_reveal_sha256"]
        verify = patch.object(review, "verified_file", wraps=review.verified_file)
        self.read = patches.enter_context(verify)

    def committed(self, path):
        self.assertEqual(path.parent, self.records)
        return path.read_bytes()

    def cli(self, *args, stdin=""):
        cmd = ["audit", "--receipt-sha", self.release["receipt_sha256"], *args]
        with (
            patch.object(sys, "argv", cmd),
            patch.object(sys, "stdin", io.StringIO(stdin)),
            redirect_stdout(io.StringIO()) as output,
        ):
            review.main()
            return [parse(line) for line in output.getvalue().splitlines()]

    def ballot(self, phase):
        lines = self.cli("view", phase)
        rows = review.rows_for(lines[1:], phase, self.release["novel"])
        codes = codes_for(rows, self.grades, phase)
        return " ".join(f"{name}:{code}" for name, code in codes.items())

    def test_complete_opaque_ballot_to_recount_and_replay(self):
        with self.assertRaises(FileNotFoundError):
            self.cli("view", "affect")
        self.assertEqual([c.args[0] for c in self.read.call_args_list], ["receipt", "content"])
        self.read.reset_mock()
        for phase in review.PHASES:
            raw = self.ballot(phase)
            with self.assertRaises(AuditError):
                self.cli("seal", phase, stdin=" ".join(reversed(raw.split())))
            self.cli("seal", phase, stdin=raw)
            with self.assertRaises(FileExistsError):
                self.cli("seal", phase, stdin=raw)
        self.assertFalse(any(c.args[0] in ("reveal", "carried") for c in self.read.call_args_list))
        with self.assertRaises(FileNotFoundError):
            self.cli("score", "--reveal-sha", self.reveal)
        self.cli("inventory")
        with self.assertRaises(AuditError):
            self.cli("score", "--reveal-sha", "e" * 64)
        self.upstream.assert_not_called()
        self.assertFalse(any(c.args[0] == "reveal" for c in self.read.call_args_list))
        with reduced_bootstrap():
            score = self.cli("score", "--reveal-sha", self.reveal)
            checked = self.cli("verify", "--reveal-sha", self.reveal)
            self.assertEqual(checked[0]["verified"], score[0]["sha256"])
            (self.records / "score.json").write_bytes(b"{}")
            with self.assertRaises(AuditError):
                self.cli("verify", "--reveal-sha", self.reveal)
        self.assertEqual(self.upstream.call_count, 3)

    def test_held_files_are_exclusive_and_altered_mask_blocks_next_phase(self):
        self.assertEqual(set(self.release), {
            "receipt_sha256", "withhold_reveal_sha256", "novel", "displays_per_phase",
        })
        for entry in self.output.iterdir():
            self.assertEqual(entry.stat().st_mode & 0o077, 0)
        self.assertNotIn(self.reveal, json.dumps(self.packets["receipt"]))
        with self.assertRaises(FileExistsError):
            export.publish(self.packets)
        self.cli("seal", "content", stdin=self.ballot("content"))
        (self.output / "content.json").write_bytes(b"[]")
        with self.assertRaises(AuditError):
            self.cli("view", "affect")
        self.upstream.assert_not_called()
