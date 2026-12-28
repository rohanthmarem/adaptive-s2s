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

from scripts import policy_delivery_common as prior
from scripts import policy_delivery_export as original
from scripts import policy_grid_common as grid
from scripts import policy_guidance as ballot
from scripts import policy_guidance_common as study
from scripts import policy_guidance_export as export
from scripts import policy_guidance_score as scoring
from scripts.policy_reply_mask import AuditError, fingerprint, sha
from tests import test_policy_grid as base

SHAPE = {
    "families": 2, "pairs": 4, "recordings": 8, "codes": 5, "scheduled": 40,
    "per_grid": 20, "occurrences": 216, "assignments_per_grid": 100,
}
LOCKS = ("a" * 64, "b" * 64)


def archived():
    f = base.fixture()
    for selection in f.ledger[2]:
        selection[study.MAIN] = selection[study.WIDE]
    f.receipt["assignment"] = fingerprint(f.ledger[2])
    items = base.project(f)
    report = base.measured(f, items)
    binding = {"pool_grid": base.SHA}
    payloads = {grid.DIRECTORY / f"{phase}.jsonl": phase.encode() for phase in study.PHASES}
    report["binding"] = binding | {k.stem: sha(v) for k, v in payloads.items()}
    path = grid.DIRECTORY / "score.json"
    payloads[path] = prior.encode(report)
    with (
        patch.object(study, "committed", side_effect=payloads.__getitem__),
        patch.dict(study.PLAN["prior"], score=sha(payloads[path])),
        patch.dict(study.PLAN, panel=SHAPE),
        patch.object(grid, "release", return_value=binding),
        patch.object(grid, "archive", return_value=(f.old, f.link)),
        patch.object(grid, "read_file", return_value=items["linkage"]),
    ):
        old = study.archive({"inputs": {"locks": {"pool_grid": base.SHA}}})
    return old, f.ledger[-1]


def captured():
    old, panel = archived()
    schedule, records = [], {}
    for i in range(4):
        row = {m: [fingerprint([i, m, j]) for j in range(5)] for m in study.NEW}
        schedule.append(row | {"text": row["steered"][0]})
        for k, mode in enumerate(study.NEW):
            for j in range(5):
                records[row[mode][j]] = {"tokens": [1000 + 10 * i + k * 100 + j, 99]}
    for i, mode, k, tokens in (
        (0, "steered", 0, [1, 99]), (0, "steered", 1, [2, 99]),
        (1, "steered", 0, [12, 99]), (1, "steered", 1, [11, 99]),
        (2, "steered", 0, [201, 99]), (2, "steered", 4, [202, 99]),
        (3, "steered", 1, [32, 99]), (3, "steered", 3, [34, 99]),
        (0, "direct", 0, [1, 98]), (0, "direct", 1, [1, 1, 1, 99]),
        (0, "direct", 2, [100, 99]), (0, "direct", 3, [1, 99]),
        (2, "direct", 3, [99]), (3, "direct", 4, [22] * 40),
        (3, "direct", 2, [35, 35, 99]),
    ):
        records[schedule[i][mode][k]] = {"tokens": tokens}
    for i, mode, k in ((1, "steered", 4), (2, "direct", 2)):
        records[schedule[i][mode][k]] = original.INTERRUPTED
    receipt = {
        "inputs": {
            "stops": base.STOPS, "schedule": fingerprint(schedule), "physical": len(records),
            "rows": 4,
        },
        "digest": fingerprint(records), "failures": 2, "timing_p50_p95": {},
    }
    return SimpleNamespace(
        panel=panel, old=old, receipt=receipt, schedule=schedule, records=records,
    )


def project(f):
    return export.project(
        f.schedule, f.records, f.panel, base.TRAIN, base.PROMPTS, f.old, f.receipt,
        {23, 35}, base.decode, Mock(),
    )


def fixture():
    f = captured()
    f.items = project(f)
    f.votes = base.grades(f.items)
    for key, (_, reply) in f.items["novel"].items():
        if reply in {"reply 201", "reply 202"}:
            f.votes["content"][key] = "UY00Y"
            f.votes["affect"][key] = "TPPPP" if reply == "reply 201" else "PPPPT"
        if reply == "reply 1":
            f.votes["content"][key] = "UYF0Y"
    data = f.items["linkage"]
    overlap = f.old.link["overlap"] | f.old.history["overlap"] | data["overlap"]
    arms = {}
    for name, rows in export.selected(data, f.old).items():
        if name == "uniform":
            continue
        valid = [r for r in rows if not (r["interrupted"] or r["limited"] or r["special"])]
        arms[name] = {
            "finished": sum(bool(r["key"]) for r in valid),
            "failed": sum(r["interrupted"] for r in rows),
            "invalid": sum(r["special"] for r in rows),
            "limited": sum(r["limited"] for r in rows),
            "empty": sum(not r["key"] for r in valid),
            "training_reuse": sum(overlap[r["key"]][0] for r in valid if r["key"]),
        }
    f.test = {"arms": arms}
    return f


def measured(*args):
    return scoring.score(*args, draws=8, expected=SHAPE)


class LedgerTests(unittest.TestCase):
    def test_two_owner_checksums_and_transitive_receipts(self):
        paths = {
            prior.receipt(name): name.encode() for name in set(study.LOCKS + study.TEST_LOCKS)
        }
        paths[prior.receipt("language")] = prior.encode({"stops": base.STOPS})
        generated = captured().receipt
        generated["design"] = grid.POOL["design_sha256"]
        generation = "scripts/v6_delivery_guidance.py"
        scored = "scripts/v6_delivery_guidance_score.py"
        generated["inputs"].update(
            locks={k: sha(paths[prior.receipt(k)]) for k in study.LOCKS},
            plan=sha(paths[prior.receipt("guidance_plan")]),
            code={generation: study.PLAN["pins"][generation]},
        )
        paths[prior.receipt(study.RECEIPTS[0])] = prior.encode(generated)
        test = {
            "design": generated["design"], "families": 2, "promotion": False,
            "semantic_review": False, "arms": dict.fromkeys(set(study.ARMS) - {"uniform"}),
            "locks": {k: sha(paths[prior.receipt(k)]) for k in study.TEST_LOCKS},
            "code": {scored: study.PLAN["pins"][scored]},
        }
        paths[prior.receipt(study.RECEIPTS[1])] = prior.encode(test)
        pins = tuple(sha(paths[prior.receipt(k)]) for k in study.RECEIPTS)
        with (
            patch.object(study, "committed", side_effect=paths.__getitem__),
            patch.dict(study.PLAN, panel=SHAPE),
        ):
            self.assertEqual(study.ledger_binding(*pins), (generated, test))
            with self.assertRaises(AuditError):
                study.ledger_binding(*reversed(pins))
            for key in ("guidance_dev", "guidance_plan", "test", "pool_grid"):
                changed = {prior.receipt(key): b"changed"}
                with patch.dict(paths, changed), self.assertRaises(AuditError):
                    study.ledger_binding(*pins)

    def test_export_checks_every_schedule_slot_and_reference_free_training_inventory(self):
        f = captured()
        train = [
            [{"utterance_id": i, "text": s, "teacher_response": base.TRAIN[2 * i + side]}
             for side in (0, 1)]
            for i, s in enumerate(base.PROMPTS)
        ]
        train.append([{"utterance_id": 9}] * 2)
        source = SimpleNamespace(
            pairs=lambda *_: {"train": train}, DATA={"totals": {}}, read_index=lambda: [],
        )
        model = SimpleNamespace(
            data=SimpleNamespace(
                read=lambda _: {
                    "inputs": {"train": {"pairs": 2, "over_limit": [9]}},
                    "tokenizer": base.SHA, "stops": base.STOPS,
                },
                reply=SimpleNamespace(qd=SimpleNamespace(
                    vocabulary_pins=lambda: base.SHA, TOKENIZER="local"
                )),
            ),
            infer=SimpleNamespace(src=source, roster=lambda: f.panel),
            ledger=Mock(return_value=(f.schedule, f.records)), validate=Mock(),
            probe=SimpleNamespace(NAMES=grid.LABELS),
        )
        tok = Mock()
        tok.from_pretrained.return_value = type("Tokenizer", (), {
            "all_special_ids": {23, 35}, "decode": staticmethod(base.decode),
            "__len__": lambda self: 2000,
        })()
        self.assertEqual(export.collect(model, tok, f.old, f.receipt), project(f))
        model.ledger.assert_called_once_with("verify")
        tok.from_pretrained.assert_called_once_with("local", local_files_only=True)
        self.assertEqual(model.validate.call_count, 38)
        for mutation in (
            lambda x: x.schedule[0].update(text=base.SHA),
            lambda x: x.panel[1][1].update(delivery=grid.LABELS[0]),
            lambda x: x.records.update({base.SHA: original.INTERRUPTED}),
        ):
            changed = deepcopy(f)
            mutation(changed)
            with self.assertRaises(AuditError):
                project(changed)

    def test_no_replacement_and_no_approximate_reuse(self):
        f = fixture()
        export.validate_projection(f.items, f.old, f.receipt, f.test)
        cells = f.items["linkage"]["cells"]["direct"][0]
        keys = [grid.identity(f.old.panel[0]["wording"], c) for c in cells]
        self.assertEqual(cells[0]["key"], cells[1]["key"])
        self.assertNotEqual(keys[0], keys[1])
        self.assertEqual(f.old.grades[keys[0]][1], "GN00Y")
        self.assertEqual(f.old.grades[keys[3]][1], "UY00Y")
        self.assertEqual(f.votes["content"][keys[1]], "UYF0Y")
        self.assertIn(keys[2], f.old.grades)
        for change in (
            lambda d, n: d["cells"]["direct"][0][0].update(request=base.SHA),
            lambda d, n: d["cells"]["steered"][1][4].update(interrupted=False),
            lambda d, n: d["cells"]["direct"][0][0].update(limited=True),
            lambda d, n: d["cells"]["direct"][0][1].update(tokens=cells[0]["tokens"]),
            lambda d, n: d["echo"].clear(),
            lambda d, n: d["overlap"].clear(),
            lambda d, n: n.pop(next(iter(n))),
            lambda d, n: n.update({keys[0]: ["tempting", "replacement"]}),
            lambda d, n: next(iter(n.values())).__setitem__(1, "different"),
        ):
            changed = deepcopy(f.items)
            change(changed["linkage"], changed["novel"])
            with self.assertRaises(AuditError):
                export.validate_projection(changed, f.old, f.receipt, f.test)
        with patch.dict(f.test["arms"][study.FOCUS], finished=0), self.assertRaises(AuditError):
            export.validate_projection(f.items, f.old, f.receipt, f.test)


class MaskedReviewTests(unittest.TestCase):
    def test_hidden_repeats_use_independent_orders_and_first_vote(self):
        novel = {fingerprint(i): ["script", "reply"] for i in range(100)}
        c = study.mask(novel, "content")
        a = study.mask(novel, "affect")
        self.assertEqual((len(c), len(a)), (150, 150))
        self.assertNotEqual(list(a.values()), list(c.values()))
        self.assertNotEqual(list(c.values()), list(grid.mask(novel, "content").values()))
        codes, seen = {}, set()
        for key, ident in c.items():
            codes[key] = "UY00Y" if ident in seen else "?????"
            seen.add(ident)
        grades, agreement = study.unmask(c, "content", codes)
        self.assertEqual(grades, dict.fromkeys(novel, "?????"))
        self.assertEqual((agreement["unknown"], agreement["same_code"]), (100, 0))

    def test_owner_and_ballot_commands_never_open_assignments_before_both_seals(self):
        f = fixture()

        def run(*args, codes=""):
            argv = ["guidance", "--sha256", digest, *args]
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdin", io.StringIO(codes)),
                redirect_stdout(io.StringIO()) as output,
            ):
                ballot.main()
            return output.getvalue()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(study, "DIRECTORY", Path(folder)),
            patch.object(study, "ROOT", Path(folder) / "private"),
            patch.object(study, "registration", return_value={}),
            patch.object(study, "archive", return_value=f.old) as hidden,
            patch.object(study, "ledger_binding", return_value=(f.receipt, f.test)) as locked,
            patch.object(study, "committed", side_effect=lambda p: p.read_bytes()),
            patch.object(ballot, "score", side_effect=measured),
            patch.object(export, "from_ledger", return_value=f.items) as owner,
        ):
            arguments = [
                "export", "--predictions-sha256", LOCKS[0], "--test-sha256", LOCKS[1],
            ]
            with patch.object(sys, "argv", arguments), redirect_stdout(io.StringIO()) as out:
                export.main()
            owner.assert_called_once_with(f.old, f.receipt)
            result = json.loads(out.getvalue())
            self.assertEqual(set(result), {"manifest_sha256"})
            digest = result["manifest_sha256"]
            self.assertEqual(digest, export.publish(f.items, {}, LOCKS))
            with self.assertRaises(AuditError):
                export.publish(f.items, {}, tuple(reversed(LOCKS)))
            hidden.reset_mock()
            locked.reset_mock()
            with self.assertRaises(FileNotFoundError):
                run("view", "affect")
            for phase in study.PHASES:
                lines = run("view", phase, "--count", "200").splitlines()
                rows = study.mask(f.items["novel"], phase)
                self.assertEqual(len(lines) - 1, len(rows))
                for line in lines[1:]:
                    self.assertEqual(set(json.loads(line)), {"id", "text", "reply"})
                entries = [f"{ident}:{f.votes[phase][key]}" for ident, key in rows.items()]
                run("record", phase, codes=entries[0])
                with self.assertRaises(AuditError):
                    run("score")
                with self.assertRaises(AuditError):
                    run("record", phase, codes=entries[0])
                hidden.assert_not_called()
                locked.assert_not_called()
                result = run("record", phase, codes=" ".join(entries[1:]))
                self.assertTrue(json.loads(result)["complete"])
            receipt = json.loads(run("score"))
            locked.assert_called_once_with(*LOCKS)
            hidden.assert_called_once_with(f.receipt)
            self.assertEqual(json.loads(run("verify"))["verified"], receipt["sha256"])
            with self.assertRaises(FileExistsError):
                run("score")
            (study.ROOT / "linkage.json").write_bytes(b"changed")
            with self.assertRaises(AuditError):
                run("verify")


class ComparisonTests(unittest.TestCase):
    def test_prior_parity_primary_swap_coverage_and_paired_contrasts(self):
        f = fixture()
        result = measured(f.items, f.old, f.receipt, f.test, f.votes)
        self.assertEqual(result["panel"], SHAPE)
        self.assertEqual(result["prior_parity"], dict.fromkeys(grid.ARMS, 4))
        self.assertEqual(len(result["contrasts"]), 42)
        self.assertEqual(set(result["arms"]), set(study.ARMS))
        for name, arm in result["arms"].items():
            self.assertEqual((arm["clips"]["n"], arm["pairs"]["n"]), (8, 4))
            if name in {"plain", "text", "uniform"}:
                self.assertNotIn("choice_correct", arm["clips"])
                self.assertEqual(arm["pairs"]["zero"], 4)
        case = result["case_support"]
        self.assertEqual(case["signed"][study.FOCUS], [1, -1, 1, 1])
        self.assertEqual(case["signed"][study.CONTROL], [1, 1, 0, 1])
        self.assertEqual(case["signed"]["steered.swapped"], [-1, 1, -1, -1])
        contrast = result["contrasts"][f"{study.FOCUS}_vs_{study.CONTROL}"]
        self.assertEqual(contrast["pairs"]["signed"]["delta"], -0.25)
        self.assertEqual(contrast["pairs"]["both_usable"]["delta"], 0)
        self.assertEqual(contrast["pairs"]["both_usable"]["higher"], 1)
        self.assertEqual(contrast["pairs"]["both_usable"]["lower"], 1)
        self.assertEqual(contrast["clips"]["any_fact"]["lower"], 1)
        self.assertEqual(result["primary_changes"]["pairs"]["identical_tokens"]["2"]["n"], 2)
        self.assertEqual(contrast["pairs"]["signed_without_training"]["delta"], -0.25)
        self.assertEqual(result["coverage"]["physical"], 40)
        self.assertEqual(result["coverage"]["failed_physical"], 2)
        self.assertEqual(result["coverage"]["by_generation_mode"]["text"]["physical"], 4)
        self.assertEqual(result["coverage"]["grid"]["direct"]["missing"], 2)
        self.assertEqual(result["coverage"]["grid"]["direct"]["limited"], 1)
        self.assertEqual(result["coverage"]["grid"]["direct"]["special"], 1)
        self.assertEqual(result["coverage"]["novel_ids_selected_primary"], 2)
        self.assertEqual(result["coverage"]["prior_interrupted_cells"], [[1, 4]])
        self.assertEqual(result["coverage"]["prior_reservations"]["predictions"]["failed_jobs"], 1)
        for name, ceiling in result["upper_bounds"].items():
            self.assertEqual(ceiling["assignments"], 100)
            self.assertEqual(len(ceiling["recount"]), 25)
            self.assertLessEqual(
                result["arms"][f"{name}.requested"]["pairs"]["signed"],
                ceiling["maxima"]["signed"],
            )
        self.assertNotIn("reply 1", json.dumps(result))
        self.assertNotIn("Please list", json.dumps(result))

    def test_missing_votes_and_historical_control_drift_fail_closed(self):
        f = fixture()
        for phase in study.PHASES:
            partial = deepcopy(f.votes)
            partial[phase].pop(next(iter(partial[phase])))
            with self.assertRaises(AuditError):
                measured(f.items, f.old, f.receipt, f.test, partial)
        for row in (
            f.old.report["arms"][study.MAIN]["pairs"],
            f.old.original["arms"]["uniform"]["pairs"],
            f.old.original["arms"]["text"]["pairs"],
            f.old.report["upper_bound"]["maxima"],
        ):
            with patch.dict(row, signed=100), self.assertRaises(AuditError):
                measured(f.items, f.old, f.receipt, f.test, f.votes)
