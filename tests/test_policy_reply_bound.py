import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from scripts import policy_reply_bound as review
from scripts import policy_reply_bound_export as export
from scripts import policy_reply_bound_metrics as metrics
from scripts import policy_reply_small as previous
from scripts import policy_reply_small_metrics as old_metrics
from scripts import policy_reply_small_tests as synthetic
from scripts.policy_reply_mask import AuditError, display_key, fingerprint, parse, sha

NONCE = "a" * 64
PREDICTIONS = "c" * 64
PINS = {"synthetic": "b" * 64}


def reduced():
    stack = synthetic.reduced_bootstrap()
    stack.enter_context(patch.dict(review.ANALYSIS["pointwise_actor_bootstrap"], draws=10))
    return stack


def fixture():
    _, past, record, data = synthetic.fixture()
    origins = {k: "original" if k in record[4] else "small" for k in past}
    names = {
        "audio": "paired", "text": "text", "residual": "paired",
        "shuffled": "shuffled", "timing": "text", "audio_text": "text",
    }
    arms = {name: deepcopy(data["replies"][key]) for name, key in names.items()}
    new = {}
    current = arms["residual"]["texts"]
    for i, clip in enumerate(data["test"]["clips"]):
        original = display_key(clip, current[i])
        current[i] += " new"
        new[display_key(clip, current[i])] = past[original]
    evidence = export.Evidence(
        data | {"replies": arms}, data["replies"], past, origins,
        {"predictions": PREDICTIONS, "prior": "d" * 64},
    )
    return evidence, new


def score(evidence, current):
    with reduced():
        return metrics.score(evidence, current)


class BoundExportTests(unittest.TestCase):
    def test_export_cli_uses_only_pinned_inputs_and_never_echoes_unmasked_rows(self):
        evidence, _ = fixture()
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(review, "ROOT", Path(name) / "private"),
            patch.object(review, "sources", return_value=PINS),
            patch.object(export, "load", return_value=evidence) as loader,
            patch.object(sys, "argv", ["export", "--predictions-sha", PREDICTIONS]),
            redirect_stdout(io.StringIO()) as log,
        ):
            export.main()
            receipt = parse(log.getvalue())
            self.assertEqual(set(receipt), {
                "receipt_sha256", "withhold_reveal_sha256", "novel", "displays_per_phase",
            })
            self.assertEqual(
                receipt["receipt_sha256"], sha((review.ROOT / "receipt.json").read_bytes()),
            )
            with self.assertRaises(AuditError):
                export.main()
            loader.assert_called_once_with(PREDICTIONS)

    def test_prediction_digest_checked_before_any_prior_or_input_access(self):
        with (
            patch.object(review.original, "committed", return_value=b"{}") as committed,
            patch.object(export, "prior") as prior,
            patch.object(Path, "read_bytes") as read,
        ):
            with self.assertRaises(AuditError):
                export.load(PREDICTIONS)
            committed.assert_called_once_with(Path(review.RULES["release"]["predictions"]))
            prior.assert_not_called()
            read.assert_not_called()

    def test_predecessor_checks_never_read_prior_ballot_or_private_data_during_masking(self):
        bindings = review.RULES["bindings"] | {str(review.REGISTRATION): review.PROTOCOL_BLOB}
        expected = {p for p in bindings if p.endswith((".py", "/protocol.json", "/reply_plan.json"))}
        mutable = dict(bindings)

        def git(command, *args):
            if command == "ls-tree":
                self.assertEqual(set(args[2:]), set(bindings))
                return "".join(f"100644 blob {v}\t{k}\n" for k, v in mutable.items()).encode()
            self.assertEqual(command, "hash-object")
            self.assertEqual(set(args[2:]), expected)
            return "\n".join(bindings[p] for p in args[2:]).encode()

        def committed(p):
            self.assertIn(p, review.SOURCES)
            return str(p).encode()

        with (
            patch.object(review.original, "git", side_effect=git),
            patch.object(review.original, "committed", side_effect=committed),
        ):
            self.assertEqual(set(review.sources()), {str(p) for p in review.SOURCES})
            mutable["experiments/policy/reply_small/affect.json"] = "0" * 40
            with self.assertRaises(AuditError):
                review.sources()

    def test_donors_once_in_group_independent_of_delivery_and_pair_order(self):
        panel = fixture()[0].data["test"]
        donors = export.donors(panel)
        self.assertEqual(sorted(donors), list(range(110)))
        groups = {}
        for i, row in enumerate(panel["clips"]):
            groups.setdefault((row["speaker"], row["script_id"]), []).append(i)
            self.assertNotEqual(i, donors[i])
            row.pop("delivery")
        for indices in groups.values():
            cycle = sorted(indices, key=lambda i: sha256(f"p24:{i}".encode()).digest())
            self.assertEqual([donors[i] for i in cycle], cycle[1:] + cycle[:1])
        panel["pairs"].reverse()
        self.assertEqual(export.donors(panel), donors)
        panel["pairs"].pop()
        with self.assertRaises(AuditError):
            export.donors(panel)

    def test_projection_rejects_donor_drift_missing_calls_and_script_leakage(self):
        data = fixture()[0].data
        panel, arms = data["test"], data["replies"]
        donor_hash = fingerprint(export.donors(panel))
        payload = {"schema": review.SCHEMA, "arms": arms}

        def load(value, **changes):
            raw = json.dumps(value).encode()
            record = {"free_sha256": sha(raw), "donors_sha256": donor_hash}
            return export.projection(raw, record | changes, panel)

        self.assertEqual(load(payload), arms)
        for change in ({"donors_sha256": NONCE}, {"free_sha256": NONCE}):
            with self.assertRaises(AuditError):
                load(payload, **change)
        for change in (
            lambda p: p.update(schema="wrong"),
            lambda p: p.update(references=[]),
            lambda p: p["arms"].pop("timing"),
            lambda p: p["arms"]["shuffled"].update(speaker=[]),
            lambda p: p["arms"]["timing"]["limited"].pop(),
            lambda p: p["arms"]["text"]["limited"].__setitem__(1, True),
            lambda p: p["arms"]["text"]["texts"].__setitem__(2, "other"),
            lambda p: p["arms"]["audio"]["texts"].__setitem__(0, None),
            lambda p: p["arms"]["audio_text"]["limited"].__setitem__(0, 1),
        ):
            other = deepcopy(payload)
            change(other)
            with self.assertRaises(AuditError):
                load(other)

    def test_prior_grade_replay_binds_old_score_and_first_exposure(self):
        packets, grades, evidence, data = synthetic.fixture()
        locks, _, _, _, old, sources, baseline = evidence
        receipt = packets["receipt"]
        novel, carried = previous.prior.partition(data, old)
        fresh = {key: grades[key] for key in novel}
        binding = {"receipt": sha(previous.encoded(receipt))}
        with reduced():
            original = old_metrics.score(data, grades, sources, baseline)
        record = {
            **original, "binding": binding, "upstream": fingerprint(locks),
            "reveal": sha(previous.encoded(packets["reveal"])),
        }
        with (
            patch.object(review.original, "committed", side_effect=lambda _: previous.encoded(record)),
            patch.object(previous, "receipt", return_value=receipt),
            patch.object(previous, "joined", return_value=(binding, fresh, packets["carried"])),
            patch.object(previous, "verified_file", return_value=packets["reveal"]),
            patch.object(export.ancestor, "replay", return_value=(data, old, sources, baseline, locks)),
        ):
            recovered, history, origin, _ = export.prior()
            self.assertEqual(recovered, data)
            self.assertEqual(history, grades)
            self.assertTrue(all(origin[k] == "small" for k in novel))
            self.assertTrue(all(origin[k] == sources[k] for k in carried))
            record["arms"]["paired"]["primary"]["signed"] = -1
            with self.assertRaises(AuditError):
                export.prior()
            record["arms"]["paired"]["primary"]["signed"] = 71
            fresh[next(iter(carried))] = ("U0", "PPPPP")
            with self.assertRaises(AuditError):
                export.prior()

    def test_exact_reuse_and_opaque_independent_masks(self):
        evidence, _ = fixture()
        output = evidence.data["replies"]["residual"]
        output["texts"][:6] = ["fixed", "Fixed", "fixed!", "fixed ", "", "<|end|>"]
        pool = export.packets(evidence, NONCE, PINS)
        self.assertNotIn(NONCE, json.dumps(pool["receipt"]))
        self.assertNotIn(PREDICTIONS, json.dumps(pool["receipt"]))
        self.assertNotIn("synthetic words", json.dumps(pool["carried"]))
        visible = {"history", "script_text", "reply", "id"}
        for phase in review.PHASES:
            self.assertTrue(all(set(row) == visible for row in pool[phase]))
            observed = Counter(row["reply"] for row in pool[phase])
            self.assertTrue(all(observed[key] == 2 for key in ("Fixed", "fixed!", "fixed ")))
            self.assertFalse(set(observed) & {"fixed", "", "<|end|>"})
        self.assertNotEqual(*[[row["reply"] for row in pool[p]] for p in review.PHASES])
        changed = export.packets(evidence, "f" * 64, PINS)
        self.assertNotEqual(pool["content"], changed["content"])


class BoundEvidenceTests(unittest.TestCase):
    def test_a_single_shared_neutral_is_still_only_one_clip(self):
        evidence, new = fixture()
        source = evidence.data["replies"]["residual"]["texts"]
        for i in range(4):
            clip = evidence.data["test"]["clips"][i]
            grade = new[display_key(clip, source[i])]
            source[i] += " " + str(i)
            new[display_key(clip, source[i])] = grade
        arm = score(evidence, new)["arms"]["residual"]
        self.assertEqual(arm["primary"].get("signed_without_repeats"), 3)
        self.assertEqual(arm["primary"]["both_usable_without_repeats"], 3)
        self.assertEqual(arm["expressive"]["signed_without_repeats"], 3)
        self.assertEqual(arm["unique"]["usable_without_repeats"], 4)
        self.assertEqual(arm["primary"]["n"], 71)

    def test_both_substantive_reversal_keeps_penalty_even_if_own_fit_is_bad(self):
        evidence, new = fixture()
        for key, (_, fits) in list(new.items()):
            new[key] = "Q0", "".join("M" if c == "T" else "T" for c in fits)
        arm = score(evidence, new)["arms"]["residual"]
        self.assertEqual(arm["unique"]["usable"], 0)
        self.assertEqual(arm["primary"]["both_usable"], 0)
        self.assertEqual(arm["primary"]["signed"], -71)
        self.assertEqual(arm["primary"].get("signed_both_substantive"), -71)

    def test_equal_outputs_cannot_count_as_distinct_adaptation(self):
        report = score(*fixture())
        text = report["arms"]["text"]
        self.assertEqual(text["primary"]["both_usable"], 71)
        self.assertEqual(text["primary"]["signed"], 0)
        self.assertEqual(text["primary"].get("both_usable_distinct"), 0)
        self.assertEqual(text["primary"]["both_usable_without_repeats"], 0)
        self.assertEqual(text["unique"]["usable_without_repeats"], 0)
        self.assertEqual(text["equal_context_words"]["n"], 3)
        self.assertEqual(text["equal_context_words"]["usable"], 1)

    def test_signed_direction_and_support_are_distinct_from_clean_progress(self):
        evidence, new = fixture()
        for key, (_, fits) in list(new.items()):
            new[key] = ("G0" if fits.startswith("T") else "Q0", fits)
        arm = score(evidence, new)["arms"]["residual"]
        self.assertEqual(arm["primary"]["signed"], 71)
        self.assertEqual(arm["primary"]["both_usable"], 0)
        self.assertEqual(arm["primary"].get("signed_both_substantive"), 0)
        self.assertEqual(arm["expressive"]["signed_both_substantive"], 44)
        self.assertEqual(arm["unique"]["clean_action"], 0)
        self.assertEqual(arm["unique"]["clean_question"], 71)
        self.assertEqual(arm["unique"]["usable_attuned"], 71)
        self.assertEqual(arm["unique"]["generic"], 39)

    def test_complete_actor_matching_strata_backend_and_directional_contrasts(self):
        report = score(*fixture())
        self.assertEqual(report["logical_outputs"], 660)
        self.assertEqual(report["coverage"]["audio"]["grading_source"]["small"], 110)
        self.assertEqual(report["coverage"]["residual"]["novel"], 110)
        self.assertEqual(report["arms"]["residual"]["primary"]["signed"], 71)
        self.assertEqual(report["arms"]["shuffled"]["primary"]["signed"], -71)
        self.assertEqual(report["arms"]["residual"]["primary"].get("signed_without_repeats"), 0)
        self.assertEqual(report["arms"]["shuffled"]["primary"]["signed_both_substantive"], -71)
        self.assertEqual(report["arms"]["residual"]["primary"]["signed_without_templates"], 0)
        self.assertEqual(report["replay"]["audio"]["exact_and_limit"], 110)
        self.assertEqual(report["replay"]["text"]["exact_and_limit"], 110)
        self.assertEqual(report["replay"]["audio"]["identical_semantic_replays"], 110)
        self.assertEqual(len(report["comparisons"]), 8)
        contrast = report["comparisons"]["residual_vs_shuffled"]
        self.assertEqual(contrast["primary"]["signed"]["delta"], 2)
        self.assertEqual(contrast["primary"]["actors"], 18)
        self.assertEqual(contrast["expressive"]["signed"]["higher"], 44)
        self.assertEqual(len(contrast["without_script"]), 3)
        self.assertEqual(contrast["exposure"]["any_prior"]["signed_difference_sum"], 142)
        self.assertEqual(contrast["overlap"]["same_words"], 0)
        self.assertNotIn("synthetic", json.dumps(report))
        self.assertNotIn("cremad_", json.dumps(report))

    def test_screened_unknown_caps_false_premises_and_divergent_replay_stay_in_denominator(self):
        evidence, new = fixture()
        audio = evidence.data["replies"]["audio"]
        audio["limited"][0] = True
        audio["texts"][1:3] = ["", "<think>"]
        for i, code in ((3, "QF"), (4, "U?"), (5, "U0")):
            audio["texts"][i] = f"synthetic i {i}"
            clip = evidence.data["test"]["clips"][i]
            new[display_key(clip, audio["texts"][i])] = (code, "OOOOO" if i == 3 else "?????")
        report = score(evidence, new)
        arm = report["arms"]["audio"]
        self.assertEqual(arm["unique"]["n"], 110)
        self.assertEqual(arm["unique"]["unknown_content"], 3)
        self.assertEqual(arm["unique"]["unknown_fit"], 4)
        self.assertEqual(arm["unique"]["flagged_question"], 1)
        self.assertEqual(arm["unique"]["overread"], 1)
        self.assertEqual(arm["unique"].get("clean_action"), 105)
        self.assertEqual(arm["unique"]["usable"], 104)
        self.assertEqual(arm["primary"]["n"], 71)
        self.assertEqual(arm["primary"]["limited"], 3)
        self.assertEqual(report["coverage"]["audio"]["screened"], 2)
        self.assertEqual(arm["by_exposure"]["screened"]["n"], 2)
        self.assertEqual(arm["by_exposure"]["screened"]["usable"], 0)
        self.assertEqual(arm["by_exposure"]["novel"]["any_fact"], 1)
        self.assertEqual(arm["by_exposure"]["prior"]["limited"], 1)
        self.assertEqual(report["replay"]["audio"]["identical_semantic_replays"], 104)
        self.assertEqual(report["replay"]["audio"]["exact_and_limit"], 104)
        self.assertEqual(report["replay"]["audio"]["exact_text"], 105)
        self.assertEqual(report["replay"]["audio"]["limit_changes"], 1)
        self.assertEqual(report["comparisons"]["residual_vs_audio"]["unique"]["any_fact"]["lower"], 1)

    def test_context_repetitions_are_counted_per_arm_without_punctuation_inflation(self):
        evidence, new = fixture()
        rows = evidence.data["replies"]["audio_text"]
        rows["texts"][0:3] = ["FIXED.", "Change", "Second"]
        for i, text in enumerate(rows["texts"][:3]):
            key = display_key(evidence.data["test"]["clips"][i], text)
            new[key] = ("U0" if i == 0 else "G0", "PPPPP")
        summary = score(evidence, new)["arms"]["audio_text"]
        self.assertIsNotNone(summary.get("equal_context_words"))
        self.assertEqual(summary["equal_context_words"]["n"], 5)
        self.assertEqual(summary["equal_context_words"]["usable"], 3 / 5)
        self.assertEqual(summary["unique"]["usable_without_repeats"], 0)
        self.assertEqual(summary["unique"]["usable"], 108)

    def test_no_new_keys_and_no_unauthorized_regrading(self):
        evidence, new = fixture()
        evidence.data["replies"]["residual"] = evidence.data["replies"]["text"]
        result = score(evidence, {})
        self.assertEqual(result["distinct_by_source"]["novel"], 0)
        self.assertEqual(result["comparisons"]["residual_vs_text"]["overlap"]["exact_and_limit"], 110)
        prior = next(iter(evidence.past))
        for extra in (new, {prior: ("QF", "OOOOO")}):
            with self.assertRaises(AuditError):
                score(evidence, extra)


class BoundCustodyTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.records = root / "records"
        self.records.mkdir()
        self.output = root / "private"
        stack.enter_context(patch.object(review, "ROOT", self.output))
        stack.enter_context(patch.object(review, "DIRECTORY", self.records))
        stack.enter_context(patch.object(review, "sources", return_value=PINS))
        stack.enter_context(patch.object(review.original, "committed", side_effect=self.committed))
        self.evidence, self.new = fixture()
        self.opened = stack.enter_context(patch.object(export, "load", return_value=self.evidence))
        self.packet = export.packets(self.evidence, NONCE, PINS)
        self.release = export.publish(self.packet)
        self.reveal = self.release["withhold_reveal_sha256"]
        self.reader = stack.enter_context(patch.object(review, "read", wraps=review.read))

    def committed(self, path):
        self.assertEqual(path.parent, self.records)
        return path.read_bytes()

    def cli(self, *args, stdin=""):
        parent = args[0] in ("score", "verify")
        command = ["p24", "--receipt-sha", self.release["receipt_sha256"], *args]
        with (
            patch.object(sys, "argv", command),
            patch.object(sys, "stdin", io.StringIO(stdin)),
            redirect_stdout(io.StringIO()) as log,
        ):
            (export if parent else review).main()
        return [parse(line) for line in log.getvalue().splitlines()]

    def ballot(self, phase):
        visible = self.cli("view", phase)[1:]
        rows = previous.rows_for(visible, phase, self.release["novel"])
        codes = synthetic.codes_for(rows, self.new, phase)
        return " ".join(f"{k}:{v}" for k, v in codes.items())

    def test_replay_only_after_two_sealed_ballots_inventory_and_release(self):
        with self.assertRaises(FileNotFoundError):
            self.cli("view", "affect")
        self.assertEqual([c.args[0] for c in self.reader.call_args_list], ["receipt", "content"])
        for phase in review.PHASES:
            ballot = self.ballot(phase)
            with self.assertRaises(AuditError):
                self.cli("seal", phase, stdin=" ".join(reversed(ballot.split())))
            self.cli("seal", phase, stdin=ballot)
            with self.assertRaises(FileExistsError):
                self.cli("seal", phase, stdin=ballot)
        self.assertFalse(any(c.args[0] in ("reveal", "carried") for c in self.reader.call_args_list))
        with self.assertRaises(FileNotFoundError):
            self.cli("score", "--reveal-sha", self.reveal)
        self.cli("inventory")
        with self.assertRaises(AuditError):
            self.cli("score", "--reveal-sha", "e" * 64)
        self.opened.assert_not_called()
        self.assertFalse(any(c.args[0] == "reveal" for c in self.reader.call_args_list))
        with reduced():
            published = self.cli("score", "--reveal-sha", self.reveal)
            verified = self.cli("verify", "--reveal-sha", self.reveal)
            self.assertEqual(published[0]["sha256"], verified[0]["verified"])
            (self.records / "score.json").write_bytes(b"{}")
            with self.assertRaises(AuditError):
                self.cli("verify", "--reveal-sha", self.reveal)
        self.assertEqual(self.opened.call_count, 3)
        for path in self.records.iterdir():
            self.assertNotIn("synthetic words", path.read_text())

    def test_altered_mask_or_sources_and_overwrite_are_blocked(self):
        with self.assertRaises(FileExistsError):
            export.publish(self.packet)
        self.assertTrue(all(not p.stat().st_mode & 0o077 for p in self.output.iterdir()))
        with patch.object(review, "sources", return_value={}):
            with self.assertRaises(AuditError):
                self.cli("view", "content")
        self.cli("seal", "content", stdin=self.ballot("content"))
        (self.output / "content.json").write_bytes(b"[]")
        with self.assertRaises(AuditError):
            self.cli("view", "affect")
        self.opened.assert_not_called()

    def test_new_mask_must_bind_even_after_correct_release(self):
        for phase in review.PHASES:
            self.cli("seal", phase, stdin=self.ballot(phase))
        self.cli("inventory")
        self.evidence.data["replies"]["audio"]["texts"][0] = "new drift"
        with self.assertRaises(AuditError):
            self.cli("score", "--reveal-sha", self.reveal)

    def test_occurrence_remap_with_same_visible_pool_fails_replay(self):
        for phase in review.PHASES:
            self.cli("seal", phase, stdin=self.ballot(phase))
        self.cli("inventory")
        texts = self.evidence.data["replies"]["audio"]["texts"]
        texts[0], texts[1] = texts[1], texts[0]
        with self.assertRaises(AuditError):
            self.cli("score", "--reveal-sha", self.reveal)

    def test_unknown_in_first_grade_survives_inconsistent_repeat(self):
        rows = self.cli("view", "content")[1:]
        entered = {}
        keys = set()
        for row in rows:
            key = display_key(row, row["reply"])
            entered[row["id"]] = "U0" if key in keys else "??"
            keys.add(key)
        self.cli("seal", "content", stdin=" ".join(f"{i}:{v}" for i, v in entered.items()))
        self.cli("seal", "affect", stdin=self.ballot("affect"))
        self.cli("inventory")
        inventory = parse((self.records / "inventory.json").read_bytes())
        self.assertEqual(inventory["agreement"]["content"]["unknown"], len(keys))
        self.assertEqual(inventory["agreement"]["content"]["same_code"], 0)
        with reduced():
            self.cli("score", "--reveal-sha", self.reveal)
        report = parse((self.records / "score.json").read_bytes())
        self.assertEqual(report["arms"]["residual"]["unique"]["unknown_content"], 110)
        self.assertEqual(report["arms"]["residual"]["primary"]["signed"], 0)

    def test_all_prior_requires_empty_seals_in_both_phases(self):
        self.evidence.data["replies"]["residual"] = self.evidence.data["replies"]["text"]
        with patch.object(review, "ROOT", self.output.with_name("all_prior")):
            self.release = export.publish(export.packets(self.evidence, NONCE, PINS))
            self.assertEqual(self.release["novel"], 0)
            for phase in review.PHASES:
                self.assertEqual(self.ballot(phase), "")
                self.cli("seal", phase)
            self.cli("inventory")
            with reduced():
                self.cli("score", "--reveal-sha", self.release["withhold_reveal_sha256"])
            report = parse((self.records / "score.json").read_bytes())
            self.assertEqual(report["logical_outputs"], 660)
            self.assertEqual(report["distinct_by_source"]["novel"], 0)
