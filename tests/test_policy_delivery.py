import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import policy_delivery as audit
from scripts import policy_delivery_common as study
from scripts import policy_delivery_export as export
from scripts import policy_delivery_score as measures
from scripts.policy_reply_mask import AuditError, fingerprint, sha

EXPECTED = {"pairs": 6, "families": 3, "recordings": 12, "occurrences": 96}
HASH = "1" * 64
STOPS = [99]
STYLES = [(0, 1), (2, 3), (4, 1), (0, 3), (4, 2), (0, 2)]
WIDE, CONTROL, PITCH, RANDOM = study.ARMS[:4]


def prediction(token):
    return {"tokens": [token, 99], "scores": [-1.0, -2.0]}


def decode(tokens, **kwargs):
    return "" if not tokens else f"response {tokens[0]}"


def records():
    panel, rows, oracle, probabilities = [], [], [], []
    for i, styles in enumerate(STYLES):
        pair = []
        for k, style in enumerate(styles):
            j = 2 * i + k
            pair.append({
                "split": "test", "utterance_id": f"slot{i}", "family_id": f"family{i // 2}",
                "text": f"synthetic turn {i}", "delivery": study.LABELS[style],
            })
            hard = 2 if j == 3 else style
            probabilities.append([int(x == hard) for x in range(5)])
            row = {arm: prediction(9) for arm in export.NAMES if arm != "oracle"}
            row[WIDE] = prediction(100 + j)
            row[CONTROL] = prediction(100 + (j ^ 1))
            row["hard_wide"] = prediction(102 if j == 3 else 100 + j)
            row["uniform"] = dict(export.INTERRUPTED) if i == 0 else prediction(8)
            rows.append(row)
            oracle.append({"oracle": prediction(100 + j)})
        panel.append(pair)
    rows[4][PITCH]["tokens"] = [50] * 40
    rows[5][PITCH]["tokens"] = [51, 99]
    rows[6][PITCH]["tokens"] = [99]
    receipts = {
        phase: {
            "logical": len(values) * len(values[0]), "rows": len(values), "stops": STOPS,
            "physical": len(values) * len(values[0]) - int(phase == "predictions"),
            "failures": int(phase == "predictions"), "digest": HASH,
        }
        for phase, values in (("predictions", rows), ("requested", oracle))
    }
    return panel, rows, oracle, probabilities, receipts


def fixture():
    panel, rows, oracle, probabilities, receipts = records()
    return export.project(
        panel, rows, oracle, probabilities, ["response 100"] * 2, receipts, STOPS, {51}, decode,
        Mock(),
    )


def ratings(items):
    grades = {
        "wording": {fingerprint(s): "I0" for s in items["wording"]},
        "content": {},
        "affect": {},
    }
    for key in items["replies"]:
        number = int(key[1].split()[-1])
        fit = ["P"] * 5
        if number >= 100:
            fit[STYLES[(number - 100) // 2][number % 2]] = "T"
        grades["content"][fingerprint(key)] = "UY00Y" if number >= 100 else "GN00Y"
        grades["affect"][fingerprint(key)] = "".join(fit)
    return grades


def score(items, grades):
    return measures.score(items, grades, draws=20, expected=EXPECTED)


class DeliveryExportTests(unittest.TestCase):
    def test_registered_public_files_and_current_code_must_match(self):
        pins = study.RULES["public_source_blobs"]
        blobs = list(pins.values()) + ["a" * 40] * len(study.SOURCES)
        correct = "\n".join(blobs).encode()
        with patch.object(study, "git", return_value=correct):
            check = study.registration()
        self.assertEqual(check["design"], sha(study.DESIGN.read_bytes()))
        self.assertEqual(set(check["sources"]), set(map(str, study.SOURCES)))
        wrong = correct[:-1] + b"0"
        with patch.object(study, "git", side_effect=[correct, wrong]):
            with self.assertRaises(AuditError):
                study.registration()

    def test_owner_requires_reference_and_both_sequential_ledger_locks(self):
        inputs = {study.receipt(k): k.encode() for k in ("posteriors", "tables", "language")}
        for name in ("predictions", "requested"):
            inputs[study.receipt(name)] = study.encode({
                "phase": name, "design": HASH, "design_hash": HASH, "rows": 440,
                "locks": {p.stem.removeprefix("delivery_"): sha(v) for p, v in inputs.items()},
            })
        test = {
            "locks": {
                k: sha(inputs[study.receipt(k)]) for k in ("predictions", "requested", "posteriors")
            },
            "families": 22, "arms": dict.fromkeys(export.NAMES), "design": HASH, "code": {},
        }
        for name in study.CHECKS:
            inputs[Path(name)] = name.encode()
            test["code"][name] = sha(name.encode())
        inputs[study.receipt("test")] = study.encode(test)
        released = sha(inputs[study.receipt("test")])
        with (
            patch.object(study, "committed", side_effect=inputs.__getitem__),
            patch.object(study, "registration", return_value={"design": HASH}),
        ):
            self.assertEqual(study.locks(released)["locks"]["test"], released)
            with self.assertRaises(AuditError):
                study.locks(HASH)
            inputs[study.receipt("language")] = b"drift"
            with self.assertRaises(AuditError):
                study.locks(released)

    def test_full_census_budget_and_unselected_interruption(self):
        panel, rows, oracle, probabilities = [], [], [], []
        for i in range(220):
            pair = []
            for side in range(2):
                pair.append({
                    "split": "test", "utterance_id": f"id{i}", "family_id": f"family{i // 10}",
                    "text": f"fictional {i}", "delivery": study.LABELS[side],
                })
                probabilities.append([int(j == side + 1) for j in range(5)])
                row = {
                    arm: prediction(
                        1000 + 100 * i + 2 * j + (0 if arm in ("text", "uniform") else side)
                    )
                    for j, arm in enumerate(export.NAMES) if arm != "oracle"
                }
                rows.append(row)
                oracle.append({"oracle": prediction(800 + side)})
            panel.append(pair)
        rows[0]["listener_fixed"] = dict(export.INTERRUPTED)
        receipts = {
            phase: {
                "logical": 440 * len(values[0]), "rows": 440, "stops": STOPS,
                "physical": 3960 if phase == "predictions" else 440,
                "failures": int(phase == "predictions"), "digest": HASH,
            }
            for phase, values in (("predictions", rows), ("requested", oracle))
        }
        items = export.project(
            panel, rows, oracle, probabilities, ["sample"], receipts, STOPS, set(), decode,
            lambda *_: None,
        )
        export.validate_projection(items, study.RULES["inclusion"])
        self.assertEqual(len(items["replies"]), 3080)
        self.assertEqual([len(study.mask(items, p)) for p in study.PHASES], [220, 3130, 3130])
        failed = items["linkage"]["reservations"]["predictions"]["failed_occurrences"]
        self.assertEqual(failed, {"listener_fixed": [0]})
        ballot = {
            "wording": dict.fromkeys(map(fingerprint, items["wording"]), "??"),
            "content": dict.fromkeys(map(fingerprint, items["replies"]), "?????"),
            "affect": dict.fromkeys(map(fingerprint, items["replies"]), "?????"),
        }
        result = measures.score(items, ballot, draws=5)
        by_arm = result["arms"].values()
        self.assertEqual(sum(x["clips"]["n"] for x in by_arm), 3520)
        self.assertEqual(sum(x["clips"]["unknown_content"] for x in by_arm), 3520)
        self.assertEqual(sum(x["pairs"]["zero"] for x in by_arm), 1760)

    def test_uses_readonly_ledgers_and_excludes_overlength_training(self):
        panel, rows, oracle, probabilities, receipts = records()
        train = [[
            {"utterance_id": "in", "teacher_response": "response 100"},
            {"utterance_id": "in", "teacher_response": "response 100"},
            {"utterance_id": "out", "teacher_response": "response 101"},
        ]]
        language = {
            "inputs": {"train": {"over_limit": ["out"], "pairs": 1}},
            "stops": STOPS, "tokenizer": {},
        }
        data = SimpleNamespace(
            read=(receipts | {"language": language}).__getitem__,
            reply=SimpleNamespace(qd=SimpleNamespace(TOKENIZER="frozen", vocabulary_pins=dict)),
        )
        infer = SimpleNamespace(
            data=data, ledger=Mock(side_effect=[rows, oracle]), validate=Mock(),
            roster=lambda: panel,
            probe=SimpleNamespace(posteriors=lambda: {WIDE: probabilities}),
            src=SimpleNamespace(
                DATA={"totals": {}}, read_index=lambda: [], pairs=lambda *_: {"train": train},
            ),
        )
        token = Mock(all_special_ids=[51], decode=decode)
        token.__len__ = Mock(return_value=1000)
        factory = Mock()
        factory.from_pretrained.return_value = token
        projected = export.collect(infer, factory)
        self.assertEqual(projected, fixture())
        self.assertEqual([call.args for call in infer.ledger.call_args_list], [(False,), (True,)])
        self.assertTrue(all(not call.kwargs for call in infer.ledger.call_args_list))
        self.assertEqual(infer.validate.call_count, 12 * len(export.NAMES) - 2)
        factory.from_pretrained.assert_called_once_with("frozen", local_files_only=True)
        self.assertEqual(projected["linkage"]["training"]["count"], 2)
        self.assertEqual(projected["linkage"]["training"]["distinct"], 1)

    def test_failed_reservation_and_aliases_remain_ungraded(self):
        items = fixture()
        export.validate_projection(items, EXPECTED)
        linked = items["linkage"]
        lock = linked["reservations"]["predictions"]
        self.assertEqual(lock["failed_jobs"], 1)
        self.assertEqual(lock["failed_occurrences"], {"uniform": [0, 1]})
        self.assertEqual(linked["arms"]["uniform"][0]["key"], None)
        self.assertTrue(linked["arms"][PITCH][4]["limited"])
        self.assertTrue(linked["arms"][PITCH][5]["special"])
        self.assertIsNone(linked["arms"][PITCH][6]["key"])
        for mutate in (
            lambda x: x["reservations"]["predictions"]["failed_occurrences"].clear(),
            lambda x: x["arms"]["hard_wide"][3].update(tokens=HASH),
            lambda x: x["arms"]["hard_wide"][0].update(marker=True),
            lambda x: x["arms"]["text"][0].update(tokens=HASH),
            lambda x: x["arms"][WIDE][0].update(key=x["arms"][WIDE][4]["key"]),
            lambda x: x["pairs"][1].update(style=[0, 0]),
            lambda x: x["arms"].pop(RANDOM),
            lambda x: x["overlap"].clear(),
        ):
            changed = deepcopy(items)
            mutate(changed["linkage"])
            with self.assertRaises(AuditError):
                export.validate_projection(changed, EXPECTED)

    def test_locked_counts_match_generation_and_reuse(self):
        items = fixture()
        counts = {
            arm: dict(failed=0, finished=12, limited=0, empty=0, invalid=0, training_reuse=0)
            for arm in study.ARMS
        }
        for arm in (WIDE, CONTROL, "hard_wide", "oracle"):
            counts[arm]["training_reuse"] = 1
        counts["uniform"].update(failed=2, finished=10)
        counts[PITCH].update(finished=9, limited=1, invalid=1, empty=1)
        export.reconcile(items, {"arms": counts})
        counts["uniform"]["failed"] = 0
        with self.assertRaises(AuditError):
            export.reconcile(items, {"arms": counts})

    def test_overlap_and_posterior_checks(self):
        _, overlap = export.training(["We have six words in this example.", "That's it!"])
        self.assertEqual(overlap(" That's it! "), [True, True, False])
        self.assertEqual(overlap("That’s IT"), [False, True, False])
        self.assertEqual(overlap("we have six words in this different case"), [False, False, True])
        self.assertEqual(export.hard_label([0.5, 0.5, 0, 0, 0]), 0)
        for bad in ([1], [1, -1, 1, 0, 0], [0] * 5, [float("nan")] * 5):
            with self.assertRaises(AuditError):
                export.hard_label(bad)

    def test_reviewer_never_opens_linkage_while_grading(self):
        items = fixture()
        evidence = {"locks": dict.fromkeys(study.RULES["release"]["required"], HASH)}
        with tempfile.TemporaryDirectory() as folder, patch.object(study, "ROOT", Path(folder)):
            files = {}
            for name, value in items.items():
                raw = study.encode(value)
                files[name] = sha(raw)
                (study.ROOT / f"{name}.json").write_bytes(raw)
            manifest = study.encode({"evidence": evidence, "files": files})
            (study.ROOT / "manifest.json").write_bytes(manifest)
            (study.ROOT / "linkage.json").write_bytes(b"changed")
            with (
                patch.object(study, "registration", return_value={}),
                patch.object(study, "locks", return_value=evidence),
            ):
                words, binding = study.read_release(sha(manifest))
                self.assertEqual(set(words), {"wording"})
                with self.assertRaises(AuditError):
                    study.read_replies(binding)
                binding["wording"] = HASH
                self.assertEqual(study.read_replies(binding), items["replies"])
                with self.assertRaises(AuditError):
                    study.read_linkage(binding)
                with self.assertRaisesRegex(AuditError, "Changed projection"):
                    study.read_linkage(binding | {"content": HASH, "affect": HASH})
                with self.assertRaises(AuditError):
                    study.read_release(HASH)

    def test_export_is_byte_stable_and_never_overwrites(self):
        evidence = {"locks": dict.fromkeys(study.RULES["release"]["required"], HASH)}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(study, "ROOT", Path(folder)),
            patch.dict(study.RULES, inclusion=EXPECTED),
            patch.object(study, "registration", return_value={}),
            patch.object(study, "locks", return_value=evidence),
            patch.object(study, "committed", return_value=b"{}"),
            patch.object(export, "reconcile") as reconcile,
            patch.object(export, "from_ledgers", return_value=fixture()),
            patch.object(sys, "argv", ["export", "--release-test-sha256", HASH]),
            redirect_stdout(io.StringIO()) as out,
        ):
            export.main()
            export.main()
            first, second = out.getvalue().splitlines()
            self.assertEqual(first, second)
            self.assertEqual(reconcile.call_count, 2)
            receipt = json.loads(first)
            self.assertEqual(set(receipt), {"manifest_sha256"})
            words, _ = study.read_release(receipt["manifest_sha256"])
            self.assertEqual(words, {"wording": fixture()["wording"]})
            changed = study.ROOT / "linkage.json"
            changed.write_bytes(b"retain me")
            with self.assertRaises(AuditError):
                export.main()
            self.assertEqual(changed.read_bytes(), b"retain me")


class DeliveryBallotTests(unittest.TestCase):
    def test_fields_independent_order_and_blind_repeats(self):
        items = fixture()
        n = len(items["replies"])
        del items["linkage"]
        content = study.mask(items, "content")
        affect = study.mask(items, "affect")
        self.assertEqual(len(content), n + min(n, 50))
        self.assertEqual(set(content.values()), set(affect.values()))
        self.assertNotEqual(list(content.values()), list(affect.values()))
        for ident, key in content.items():
            self.assertEqual(set(study.display("content", ident, key)), {"id", "text", "reply"})
        codes, seen = {}, set()
        for ident, key in content.items():
            codes[ident] = "?????" if key in seen else "UY00Y"
            seen.add(key)
        grades, repeat = study.unmask(content, "content", codes)
        self.assertEqual(set(grades.values()), {"UY00Y"})
        self.assertEqual(repeat["same_code"], 0)
        self.assertEqual(repeat["field_transitions"]["move"], {"U?": min(n, 50)})
        items["replies"].reverse()
        self.assertEqual(content, study.mask(items, "content"))
        items["replies"].append(items["replies"][0])
        with self.assertRaises(AuditError):
            study.mask(items, "content")

    def test_large_mask_and_abstentions(self):
        items = {"wording": ["x"], "replies": [["x", str(i)] for i in range(110)]}
        mask = study.mask(items, "affect")
        self.assertEqual(len(mask), 160)
        codes = dict.fromkeys(mask, "?????")
        grades, agreement = study.unmask(mask, "affect", codes)
        self.assertEqual(agreement["unknown"], len(grades))
        self.assertEqual(agreement["same_code"], 50)
        self.assertFalse(study.valid_code("affect", "TTTTT"))
        self.assertFalse(study.valid_code("content", "UY00"))
        self.assertTrue(study.valid_code("content", "QNFR?"))
        self.assertTrue(study.valid_code("wording", "??"))

    def test_append_only_coverage(self):
        rows = study.mask(fixture(), "wording")
        stamp = audit.header({}, "wording", rows)
        raw = audit.extend(b"", stamp, rows, {"W0001": "C0"})
        for invalid in ({"W0001": "S0"}, {"W0002": "K0"}, {"W0003": "I0"}, {}):
            with self.assertRaises(AuditError):
                audit.extend(raw, stamp, rows, invalid)
        with self.assertRaises(AuditError):
            audit.restore(raw[:-1], stamp, rows)
        with self.assertRaises(AuditError):
            audit.restore(raw, stamp | {"phase": "affect"}, rows)
        more = audit.extend(raw, stamp, rows, {"W0002": "??"})
        self.assertEqual(audit.restore(more, stamp, rows), {"W0001": "C0", "W0002": "??"})

    def test_cli_requires_committed_complete_ballots_before_unmask(self):
        items = fixture()
        visible = {"wording": items["wording"]}
        grades = ratings(items)

        def run(*args, codes=""):
            argv = ["delivery", "--sha256", HASH, *args]
            with patch.object(sys, "argv", argv), patch.object(sys, "stdin", io.StringIO(codes)):
                with redirect_stdout(io.StringIO()) as out:
                    audit.main()
                return out.getvalue()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(study, "DIRECTORY", Path(folder)),
            patch.object(study, "read_release", return_value=(visible.copy(), {"release": HASH})),
            patch.object(study, "read_replies", return_value=items["replies"]) as replies,
            patch.object(study, "read_linkage", return_value=items["linkage"]) as hidden,
            patch.object(study, "committed", side_effect=lambda p: p.read_bytes()),
            patch.object(audit, "score", side_effect=score),
        ):
            with self.assertRaises(FileNotFoundError):
                run("view", "content")
            replies.assert_not_called()
            for phase in study.PHASES:
                rows = study.mask(items, phase)
                tokens = [f"{k}:{grades[phase][fingerprint(v)]}" for k, v in rows.items()]
                self.assertEqual(len(run("view", phase, "--count", "1").splitlines()), 2)
                run("record", phase, codes=tokens[0])
                with self.assertRaises(AuditError):
                    run("score")
                hidden.assert_not_called()
                out = run("record", phase, codes=" ".join(tokens[1:]))
                self.assertTrue(json.loads(out)["complete"])
            run("score")
            self.assertIn("verified", run("verify"))
            with self.assertRaises(FileExistsError):
                run("score")


class DeliveryScoringTests(unittest.TestCase):
    def test_cross_phase_divergence_is_retained(self):
        items = fixture()
        arms = items["linkage"]["arms"]
        arms["oracle"][0] = arms[CONTROL][0]
        result = score(items, ratings(items))
        self.assertEqual(result["hard_oracle_divergent"], [0])
        self.assertEqual(result["hard_oracle_verified"], 10)
        self.assertEqual(result["arms"]["oracle"]["pairs"]["n"], 6)

    def test_signed_contrasts_and_coverage(self):
        items = fixture()
        s = score(items, ratings(items))
        self.assertEqual(s["arms"][WIDE]["pairs"]["signed"], 6)
        self.assertEqual(s["arms"][CONTROL]["pairs"]["signed"], -6)
        self.assertEqual(s["arms"][WIDE]["pairs"]["signed_without_training"], 5)
        self.assertEqual(s["arms"][WIDE]["pairs"]["signed_without_templates"], 5)
        self.assertEqual(s["arms"]["uniform"]["clips"]["interrupted"], 2)
        self.assertEqual(s["arms"][PITCH]["clips"]["empty"], 1)
        self.assertEqual(s["arms"][PITCH]["clips"]["limited"], 1)
        self.assertEqual(s["arms"][PITCH]["clips"]["special"], 1)
        self.assertEqual(s["arms"]["text"]["pairs"]["zero"], 6)
        self.assertEqual(s["hard_oracle_verified"], 11)
        main = s["contrasts"][f"{WIDE}_vs_{CONTROL}"]["pairs"]
        self.assertEqual(main["signed"]["delta"], 2)
        self.assertEqual(main["signed"]["positive_families"], 3)
        self.assertEqual(main["signed"]["interval"], [2, 2])
        self.assertEqual(len(s["primary_omit_family"]), 3)
        self.assertNotIn("synthetic turn", json.dumps(s))
        self.assertNotIn("response 100", json.dumps(s))

    def test_task_and_grounding_guards(self):
        items = fixture()
        grades = ratings(items)
        panel = items["linkage"]
        key = panel["arms"][WIDE][0]["key"]
        wording = panel["pairs"][0]["wording"]
        for word, code, expected in (
            ("I0", "QY0JY", 5), ("I1", "QY0JY", 6), ("S0", "QY0JY", 6),
            ("C0", "UY0RY", 5), ("C0", "UY0VY", 5), ("C0", "UY00Y", 6),
            ("I0", "UYB0Y", 5), ("I0", "UY00N", 5), ("I0", "UY?0Y", 5),
            ("I0", "GN00Y", 5), ("??", "UY00Y", 5),
        ):
            grades["wording"][wording], grades["content"][key] = word, code
            result = score(items, grades)["arms"][WIDE]
            self.assertEqual(result["pairs"]["signed"], expected)
            if code == "GN00Y":
                self.assertEqual(result["pairs"]["broad_signed"], 6)
                self.assertEqual(result["clips"]["generic_substitution"], 1)

    def test_unknown_counterfactual_and_missing_are_retained(self):
        items = fixture()
        grades = ratings(items)
        key = items["linkage"]["arms"][WIDE][0]["key"]
        grades["affect"][key] = "T?PPP"
        counts = score(items, grades)["arms"][WIDE]["pairs"]
        self.assertEqual((counts["n"], counts["eligible"], counts["both_usable"]), (6, 5, 6))
        self.assertEqual(counts["signed"], 5)
        grades["content"].pop(key)
        with self.assertRaises(AuditError):
            score(items, grades)
