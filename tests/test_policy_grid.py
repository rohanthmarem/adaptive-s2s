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
from scripts import policy_delivery_score as metrics
from scripts import policy_grid as ballot
from scripts import policy_grid_common as grid
from scripts import policy_grid_export as export
from scripts import policy_grid_score as scoring
from scripts.policy_reply_mask import AuditError, fingerprint, sha

SHA = "4" * 64
STOPS = [99, 98]
STYLES = [(0, 1), (2, 3), (0, 4), (1, 3)]
HARD = [(1, 0), (2, 2), (0, 4), (1, 3)]
POOLED = [(0, 1), (0, 1), (0, 4), (1, 3)]
SHAPE = {
    "families": 2, "pairs": 4, "recordings": 8, "codes": 5, "cells": 20,
    "occurrences": 64, "choices_per_pair": 25, "assignments": 100,
}
PROMPTS = ["Please list six blue birds in order", "Another request"]
TRAIN = ["reply 32", "a", "b", "c"]


def generated(*tokens):
    return {"tokens": list(tokens), "scores": [-1.0, -2.0]}


def decode(tokens, **kwargs):
    if not tokens:
        return "   "
    return "<|special|>" if tokens[0] == 35 else f"reply {tokens[0]}"


def grade(reply, fresh):
    if reply == "reply 21":
        return "UYF0Y", "OPPPP"
    if reply == "reply 25":
        return "?????", "?????"
    if fresh and reply == "reply 1":
        return "GN00Y", "PPPPP"
    return {
        "reply 1": ("UY00Y", "TPPPP"),
        "reply 2": ("UY00Y", "PTPPP"),
        "reply 11": ("UY00Y", "PPTMP"),
        "reply 12": ("UY00Y", "PPMTP"),
        "reply 32": ("UY00Y", "PTPPP"),
        "reply 34": ("UY00Y", "PPPTP"),
        "reply 23": ("UY00Y", "TPPPP"),
        "reply 22": ("UY00Y", "PPPPT"),
    }.get(reply, ("GN00Y", "PPPPP"))


def archive():
    panel, rows, oracle, posteriors = [], [], [], []
    for i, styles in enumerate(STYLES):
        members = []
        for k, label in enumerate(styles):
            members.append({
                "split": "test", "utterance_id": f"s{i}", "family_id": f"f{i // 2}",
                "text": "Please list six blue birds in a hurry" if i == 0 else f"question {i}",
                "delivery": grid.LABELS[label],
            })
            pred = {name: generated(100 + i, 99) for name in original.NAMES if name != "oracle"}
            pred["hard_wide"] = generated(10 * i + HARD[i][k] + 1, 99)
            rows.append(pred)
            oracle.append({"oracle": generated(10 * i + label + 1, 99)})
            posteriors.append([int(j == HARD[i][k]) for j in range(5)])
        panel.append(members)
    rows[0]["listener_fixed"] = original.INTERRUPTED
    receipts = {
        name: {
            "rows": 8, "stops": STOPS, "physical": 8, "logical": 8 * len(values[0]),
            "digest": SHA, "failures": int(name == "predictions"),
        }
        for name, values in (("predictions", rows), ("requested", oracle))
    }
    prior_items = original.project(
        panel, rows, oracle, posteriors, TRAIN, receipts, STOPS, {23}, decode, Mock()
    )
    votes = {
        "wording": {fingerprint(s): "I0" for s in prior_items["wording"]},
        "content": {}, "affect": {},
    }
    for display in prior_items["replies"]:
        key = fingerprint(display)
        votes["content"][key], votes["affect"][key] = grade(display[1], False)
    old = metrics.score(prior_items, votes, draws=4, expected=SHAPE)
    return panel, old, prior_items["linkage"]


def fixture():
    panel, old, link = archive()
    payload = [[generated(i * 10 + k + 1, 99) for k in range(5)] for i in range(4)]
    payload[0][2] = generated(1, 98)
    payload[0][3] = generated(1, 1, 99)
    payload[1][4] = original.INTERRUPTED
    payload[2][1] = generated(*([22] * 40))
    payload[2][2] = generated(23, 99)
    payload[2][3] = generated(99)
    requests = [[fingerprint([i, k]) for k in range(5)] for i in range(4)]
    every, assigned, rows = [], [], []
    for i in range(4):
        for side in (0, 1):
            every.append(dict(zip(grid.LABELS, requests[i], strict=True)))
            rows.append(dict(zip(grid.LABELS, payload[i], strict=True)))
            selection = dict.fromkeys(grid.PREDICTORS, requests[i][4])
            selection[grid.HARD] = requests[i][HARD[i][side]]
            selection[grid.WIDE] = requests[i][POOLED[i][side]]
            assigned.append(selection)
    stats = {"physical": 20, "interrupted": 1}
    ledger = ([rows, deepcopy(rows)], stats, assigned, every, [None] * 8, panel)
    receipt = {
        "physical": 20, "new": 11, "failures": 1, "previous_failures": 0,
        "sources": SHA, "digest": SHA,
        "counts": {"predictions": 7, "requested": 2}, "stops": STOPS,
        "grid": fingerprint(requests), "assignment": fingerprint(assigned),
    }
    return SimpleNamespace(ledger=ledger, old=old, link=link, receipt=receipt)


def project(f):
    return export.project(f.ledger, f.link, TRAIN, PROMPTS, f.receipt, {23}, decode, Mock())


def grades(items):
    result = {"content": {}, "affect": {}}
    for key, (_, reply) in items["novel"].items():
        result["content"][key], result["affect"][key] = grade(reply, True)
    return result


def measured(f, items, votes=None):
    with patch.dict(grid.PLAN, panel=SHAPE):
        return scoring.score(
            items, f.old, f.link, f.receipt, votes if votes is not None else grades(items),
            draws=10,
        )


class ProjectionTests(unittest.TestCase):
    def test_owner_command_binds_frozen_design_and_releases_only_digest(self):
        f = fixture()
        mock_blobs = b"x\n" * len(grid.SOURCES)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(grid, "ROOT", Path(folder)),
            patch.object(grid, "git", return_value=mock_blobs),
            patch.object(prior, "registration", return_value={"design": grid.POOL["design_sha256"]}),
            patch.object(grid, "archive", return_value=(f.old, f.link)),
            patch.object(grid, "ledger_binding", return_value=f.receipt),
            patch.object(export, "from_ledger", return_value=project(f)) as owner,
            patch.object(sys, "argv", ["export", "--grid-sha256", SHA]),
            redirect_stdout(io.StringIO()) as output,
        ):
            export.main()
            owner.assert_called_once_with(f.link, f.receipt)
            message = json.loads(output.getvalue())
            self.assertEqual(set(message), {"manifest_sha256"})
            binding = grid.release(message["manifest_sha256"])
            self.assertEqual(binding["pool_grid"], SHA)
            self.assertEqual(grid.read_file(binding, "novel"), project(f)["novel"])
            with patch.dict(grid.PLAN, pool_design=SHA), self.assertRaises(AuditError):
                grid.registration()

    def test_archive_uses_prior_ballot_and_projection_locks(self):
        f = fixture()
        old = f.old
        payloads = {
            prior.DIRECTORY / f"{phase}.jsonl": phase.encode() for phase in prior.PHASES
        }
        old["binding"] = {
            "release": grid.PLAN["prior"]["release"],
            **{path.stem: sha(raw) for path, raw in payloads.items()},
        }
        path = prior.DIRECTORY / "score.json"
        payloads[path] = prior.encode(old)
        with (
            patch.object(grid, "committed", side_effect=payloads.__getitem__),
            patch.dict(grid.PLAN["prior"], score=sha(payloads[path])),
            patch.object(prior, "read_linkage", return_value=f.link) as recover,
        ):
            archived, link = grid.archive()
            self.assertEqual(archived["binding"], old["binding"])
            self.assertEqual(link, f.link)
            payloads[prior.DIRECTORY / "affect.jsonl"] = b"changed"
            with self.assertRaises(AuditError):
                grid.archive()
            recover.assert_called_once_with(old["binding"])

    def test_binding_checks_original_grid_code_and_all_source_receipts(self):
        sources = {
            grid.prior.receipt(name): name.encode()
            for name in (*grid.LOCKS, "language")
        }
        sources[prior.receipt("language")] = prior.encode({"stops": STOPS})
        sources.update({Path(name): name.encode() for name in grid.PRODUCERS})
        receipt = fixture().receipt | {
            "logical": 40, "selected": 21 * 8, "design": grid.POOL["design_sha256"],
            "locks": {name: sha(sources[prior.receipt(name)]) for name in grid.LOCKS},
            "code": {name: sha(sources[Path(name)]) for name in grid.PRODUCERS},
        }
        path = prior.receipt("pool_grid")
        sources[path] = prior.encode(receipt)
        digest = sha(sources[path])
        with (
            patch.object(grid, "committed", side_effect=sources.__getitem__),
            patch.dict(grid.PLAN, panel=SHAPE, pool_design=receipt["locks"]["pool_plan"]),
        ):
            self.assertEqual(grid.ledger_binding(digest), receipt)
            with self.assertRaises(AuditError):
                grid.ledger_binding(SHA)
            for key in (prior.receipt("test"), prior.receipt("pool_dev"), Path(grid.PRODUCERS[0])):
                with patch.dict(sources, {key: b"modified"}), self.assertRaises(AuditError):
                    grid.ledger_binding(digest)

    def test_only_owner_verification_and_local_tokenization(self):
        f = fixture()
        train = [
            [{"utterance_id": i, "text": p, "teacher_response": TRAIN[2 * i + j]}
             for j in (0, 1)]
            for i, p in enumerate(PROMPTS)
        ]
        train.append([{"utterance_id": 3}] * 2)
        data = SimpleNamespace(
            read=lambda name: {
                "inputs": {"train": {"pairs": 2, "over_limit": [3]}},
                "tokenizer": SHA, "stops": STOPS,
            },
            reply=SimpleNamespace(qd=SimpleNamespace(vocabulary_pins=lambda: SHA, TOKENIZER="old")),
        )
        upstream = SimpleNamespace(
            data=data, ledger=Mock(return_value=f.ledger),
            probe=SimpleNamespace(NAMES=grid.LABELS),
            infer=SimpleNamespace(
                src=SimpleNamespace(
                    read_index=lambda: [], DATA={"totals": {}}, pairs=lambda *_: {"train": train}
                ),
                validate=Mock(),
            ),
        )
        factory = Mock()
        tokenizer = Mock(all_special_ids=[23], decode=decode)
        tokenizer.__len__ = Mock(return_value=1000)
        factory.from_pretrained.return_value = tokenizer
        items = export.collect(upstream, factory, f.link, f.receipt)
        upstream.ledger.assert_called_once_with("verify")
        factory.from_pretrained.assert_called_once_with("old", local_files_only=True)
        self.assertEqual(upstream.infer.validate.call_count, 19 * 4)
        self.assertEqual(items, project(f))
        self.assertEqual(set(items), {"novel", "linkage"})
        self.assertNotIn("reply 32", json.dumps(items))
        self.assertNotIn("scores", json.dumps(items))

    def test_changed_alias_token_or_schedule_stops_export(self):
        for mutation in (
            lambda x: x[0][1][0].update(neutral=generated(5, 99)),
            lambda x: x[0][1][3].update(sarcastic=generated(5, 99)),
            lambda x: x[3][1].update(happy=SHA),
            lambda x: x[2][2].update({grid.WIDE: x[3][4]["happy"]}),
            lambda x: x[5][0][0].update(utterance_id="other"),
            lambda x: x[5][0][0].update(delivery="happy"),
        ):
            f = fixture()
            mutation(f.ledger)
            with self.assertRaises(AuditError):
                project(f)

    def test_earliest_grid_identity_and_novel_inventory_are_locked(self):
        f = fixture()
        items = project(f)
        export.validate_projection(items, f.old, f.link, f.receipt)
        for mutation in (
            lambda a, b: a["choices"][2].update({grid.WIDE: 1}),
            lambda a, b: a["choices"][1].update({grid.HARD: 3}),
            lambda a, b: a["choices"][3].update({grid.WIDE: True}),
            lambda a, b: a["cells"][1][4].update(interrupted=False, tokens=SHA),
            lambda a, b: a["cells"][2][4].update(marker=True),
            lambda a, b: a["cells"][3][1].update(request=SHA),
            lambda a, b: a["cells"][0][2].update(request=a["cells"][0][1]["request"]),
            lambda a, b: a["cells"][0][2].update(tokens=a["cells"][0][0]["tokens"]),
            lambda a, b: a["overlap"].clear(),
            lambda a, b: b.pop(next(iter(b))),
            lambda a, b: b.update({SHA: ["new", "unlinked"]}),
            lambda a, b: next(iter(b.values())).__setitem__(1, "modified"),
        ):
            x = deepcopy(items)
            mutation(x["linkage"], x["novel"])
            with self.assertRaises(AuditError):
                export.validate_projection(x, f.old, f.link, f.receipt)

    def test_duplicate_reference_score_changes_do_not_change_displays(self):
        f = fixture()
        before = project(f)
        f.ledger[0][1][0]["neutral"]["scores"] = [-3.0, -3.0]
        self.assertEqual(project(f), before)

    def test_byte_binding_no_overwrite_no_early_access(self):
        items = project(fixture())
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(grid, "ROOT", Path(folder)),
            patch.object(grid, "registration", return_value={}),
        ):
            owner = export.publish(items, {}, SHA)
            self.assertEqual(owner, export.publish(items, {}, SHA))
            release = grid.release(owner)
            self.assertEqual(grid.read_file(release, "novel"), items["novel"])
            with self.assertRaises(AuditError):
                grid.read_file(release, "linkage")
            with self.assertRaises(AuditError):
                grid.read_file(release | {"content": SHA}, "linkage")
            path = grid.ROOT / "linkage.json"
            path.write_bytes(b"retain")
            self.assertEqual(grid.read_file(release, "novel"), items["novel"])
            with self.assertRaises(AuditError):
                grid.read_file(release | {"content": SHA, "affect": SHA}, "linkage")
            with self.assertRaises(AuditError):
                export.publish(items, {}, SHA)
            self.assertEqual(path.read_bytes(), b"retain")
            with self.assertRaises(AuditError):
                grid.release(SHA)


class BallotTests(unittest.TestCase):
    def test_independent_orders_hidden_repeats_first_grade_wins(self):
        novel = {fingerprint(i): ["same", "same"] for i in range(100)}
        a = grid.mask(novel, "content")
        b = grid.mask(novel, "affect")
        self.assertEqual(len(a), 150)
        self.assertEqual(set(a.values()), set(b.values()))
        self.assertNotEqual(list(a.values()), list(b.values()))
        self.assertEqual(grid.mask(dict(reversed(list(novel.items()))), "content"), a)
        seen, codes = set(), {}
        for ident, key in a.items():
            codes[ident] = "?????" if key in seen else "UY00Y"
            seen.add(key)
        grades, agreement = grid.unmask(a, "content", codes)
        self.assertEqual(grades, dict.fromkeys(novel, "UY00Y"))
        self.assertEqual((agreement["repeated"], agreement["same_code"]), (50, 0))
        self.assertEqual(agreement["field_transitions"]["move"], {"U?": 50})
        codes["C0001"] = "bad"
        with self.assertRaises(AuditError):
            grid.unmask(a, "content", codes)

    def test_cli_only_reads_sealed_linkage_after_complete_ballots(self):
        f = fixture()
        items = project(f)
        votes = grades(items)

        def run(*args, codes=""):
            argv = ["grid", "--sha256", digest, *args]
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdin", io.StringIO(codes)),
                redirect_stdout(io.StringIO()) as output,
            ):
                ballot.main()
            return output.getvalue()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(grid, "DIRECTORY", Path(folder)),
            patch.object(grid, "ROOT", Path(folder) / "private"),
            patch.object(grid, "registration", return_value={}),
            patch.object(grid, "archive", return_value=(f.old, f.link)) as hidden,
            patch.object(grid, "ledger_binding", return_value=f.receipt) as ledger,
            patch.object(grid, "committed", side_effect=lambda p: p.read_bytes()),
            patch.dict(grid.PLAN, panel=SHAPE),
            patch.object(ballot, "score", side_effect=lambda *args: scoring.score(*args, draws=8)),
        ):
            digest = export.publish(items, {}, SHA)
            with self.assertRaises(FileNotFoundError):
                run("view", "affect")
            for phase in grid.PHASES:
                displays = run("view", phase).splitlines()[1:]
                rows = grid.mask(items["novel"], phase)
                self.assertEqual(len(displays), len(rows))
                for line in displays:
                    self.assertEqual(set(json.loads(line)), {"id", "text", "reply"})
                entries = [f"{ident}:{votes[phase][key]}" for ident, key in rows.items()]
                run("record", phase, codes=entries[0])
                with self.assertRaises(AuditError):
                    run("score")
                with self.assertRaises(AuditError):
                    run("record", phase, codes=entries[0])
                hidden.assert_not_called()
                ledger.assert_not_called()
                result = run("record", phase, codes=" ".join(entries[1:]))
                self.assertTrue(json.loads(result)["complete"])
            result = json.loads(run("score"))
            ledger.assert_called_once_with(SHA)
            self.assertEqual(sha((grid.DIRECTORY / "score.json").read_bytes()), result["sha256"])
            self.assertEqual(json.loads(run("verify"))["verified"], result["sha256"])
            with self.assertRaises(FileExistsError):
                run("score")


class ScoringTests(unittest.TestCase):
    def test_exhaustive_bounds_and_paired_contrasts(self):
        f = fixture()
        result = measured(f, project(f))
        self.assertEqual(set(result["arms"]), set(grid.ARMS))
        self.assertEqual(len(result["contrasts"]), 7)
        self.assertEqual(result["upper_bound"]["assignments"], 100)
        self.assertEqual(len(result["upper_bound"]["recount"]), 25)
        bounds = result["upper_bound"]["maxima"]
        self.assertEqual(bounds["signed"], 3)
        self.assertEqual(bounds["signed_without_training"], 2)
        self.assertEqual(bounds["signed_without_input_or_reply_training"], 1)
        self.assertEqual(bounds["signed_without_grid_templates"], 1)
        self.assertEqual((bounds["both_usable"], bounds["same_code_both_usable"]), (3, 2))
        self.assertEqual((bounds["usable_clips"], bounds["same_code_usable_clips"]), (6, 5))
        self.assertTrue(all(
            row["pairs"]["signed"] == 0
            for row in result["upper_bound"]["constant_code"].values()
        ))
        self.assertEqual(result["case_support"]["signed"][grid.WIDE], [1, 1, 0, 1])
        self.assertEqual(result["case_support"]["signed"][grid.HARD], [-1, 0, 0, 1])
        self.assertEqual(result["case_support"]["signed"]["oracle"], [1, 0, 0, 1])
        primary = result["contrasts"][f"{grid.WIDE}_vs_{grid.HARD}"]["pairs"]["signed"]
        self.assertEqual((primary["delta"], primary["higher"], primary["equal"]), (0.75, 2, 2))
        self.assertEqual(result["arms"]["oracle"]["pairs"]["missed_despite_correct"], 1)
        self.assertEqual(result["upper_bound"]["diagnosis"]["no_grounded_output"], 1)
        self.assertEqual(result["upper_bound"]["diagnosis"]["support_possible"], 3)
        self.assertEqual(result["upper_bound"]["by_style"]["neutral"]["any_usable"], 1)
        changes = result["contrasts"][f"{grid.WIDE}_vs_{grid.HARD}"]["by_requested_accuracy_change"]
        self.assertEqual(changes["fewer_correct"]["signed_change"], 1)
        self.assertEqual(changes["more_correct"]["signed_change"], 2)
        self.assertEqual(result["prior_parity"][grid.HARD]["matching"], 8)
        self.assertNotIn("reply 11", json.dumps(result))
        self.assertNotIn("Please list", json.dumps(result))

    def test_denominators_leakage_neutral_and_unsupported(self):
        f = fixture()
        items = project(f)
        result = measured(f, items)
        audit = result["coverage"]
        self.assertEqual((audit["grid"], audit["reused_ids"], audit["novel_ids"]), (20, 8, 10))
        self.assertEqual(audit["new_tokens_matching_old_visible"], 2)
        self.assertEqual(audit["multiple_ids_per_display"], 1)
        self.assertEqual(audit["interrupted_cells"], [[1, 4]])
        self.assertEqual(audit["input_overlap"], [0, 0, 1])
        self.assertEqual(audit["prior_reservations"]["predictions"]["failed_jobs"], 1)
        self.assertEqual((audit["limited"], audit["special"], audit["marker"]), (1, 1, 1))
        for values in result["arms"].values():
            self.assertEqual((values["clips"]["n"], values["pairs"]["n"]), (8, 4))
        self.assertEqual(result["arms"][grid.ARMS[2]]["clips"]["interrupted"], 2)
        neutral = result["arms"][grid.WIDE]["by_style"]["neutral"]
        self.assertEqual((neutral["n"], neutral["any_fact"], neutral["overread"]), (2, 1, 1))
        missing = grades(items)
        missing["content"].pop(next(iter(missing["content"])))
        with self.assertRaises(AuditError):
            measured(f, items, missing)

    def test_earliest_request_wins_when_historical_oracle_disagrees(self):
        f = fixture()
        items = project(f)
        f.link["arms"]["oracle"][2] = deepcopy(f.link["arms"]["oracle"][3])
        result = measured(f, items)
        self.assertEqual(result["prior_parity"]["oracle"]["divergent"], [2])
        self.assertEqual(result["case_support"]["choices"]["oracle"][2:4], [2, 3])
