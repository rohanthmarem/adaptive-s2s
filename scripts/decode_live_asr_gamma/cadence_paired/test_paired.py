from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from ..cadence import analysis, test_runner
from ..cadence.schedule import PACKET
from . import panel, protocol, report, run


def rows():
    return [
        {
            "kind": k, "meeting": site + str(i), "samples": (50 + i) * PACKET,
            "id": f"{k}/{site}/{i}",
        }
        for k, data in panel.TARGET["by_length"].items()
        for site, count in data["by_site"].items()
        for i in range(count)
    ]


def portion(total, i, n):
    return total // n + int(i < total % n)


def observations():
    references, batches = test_runner.panel()
    buckets = defaultdict(list)
    for r in panel.allocation(rows()):
        buckets[r["block"], r["kind"]].append(r["meeting"])
    indices = Counter()
    for ref in references:
        kind = ref["kind"]
        data = panel.TARGET["by_length"][kind]
        i = indices[kind]
        ref["words"] = ["hi"] * portion(data["words"], i, 12)
        ref["ordinal"] = i
        ref["meeting"] = buckets[ref["block"], kind].pop()
        ref["samples"] = PACKET * portion(round(data["input_s"] / 0.032), i, 12)
        indices[kind] += 1
    by_id = {r["id"]: r for r in references}
    for batch in batches:
        for row in batch["primary"]:
            ref = by_id[row["id"]]
            row.update(ref)
            n = len(row["words"])
            packets = row["samples"] // PACKET
            group = panel.STRICT["by_length"][ref["kind"]]
            short = portion(group["short_words"], ref["ordinal"], 12)
            fillers = portion(group["fillers"], ref["ordinal"], 12)
            row["counts"].update(
                ref=n, hyp=n, n=1, substitutions=0, deletions=0, insertions=0,
                empty=0, both=n, short=short, fillers=fillers,
            )
            row["positions"].update(
                matched=(1 << n) - 1, both=(1 << n) - 1, short=(1 << short) - 1, fillers=(1 << fillers) - 1,
            )
            row.update(callback=[1.0] * packets, arrival=[0.5] * packets, blocking=[2.0] * packets)
            turn = test_runner.turn(row["samples"], batch["arm"] == "cadence")
            turn["lexical"] = n
            turn["ms"].update(queue=0.5, recognition=turn["ms"]["endpoint"] - 1.5)
            row["endpoints"] = [turn]
    return references, batches


class MatchedPanel(unittest.TestCase):
    def test_pinned_mixed_blocks_are_input_order_independent(self):
        pool = rows()
        ordered = panel.allocation(pool)
        self.assertEqual(ordered, panel.allocation(pool[::-1]))
        self.assertEqual(len({r["id"] for r in ordered}), 36)
        for i, label in enumerate(("A", "B")):
            sub = [r for r in ordered if r["block"] == i]
            self.assertEqual(Counter(r["kind"] for r in sub), {"brief": 6, "regular": 6, "long": 6})
            self.assertEqual(Counter(r["meeting"][:2] for r in sub), {"EN": 9, "IN": 9})
            for kind, counts in panel.PAIR["block_counts"][label].items():
                self.assertEqual(Counter(r["meeting"][:2] for r in sub if r["kind"] == kind), counts)
            keys = [[panel.PAIR["seed"], "order", label, r["id"]] for r in sub]
            hashes = [hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest() for key in keys]
            self.assertEqual(hashes, sorted(hashes))
        seats = {r["id"]: r["block"] for r in ordered}
        self.assertEqual(seats["brief/EN/3"], 0)
        self.assertEqual(seats["regular/EN/1"], 1)
        self.assertTrue(all(seats[f"long/EN/{i}"] != seats[f"long/EN/{i + 1}"] for i in range(0, 8, 2)))

    def test_duplicate_missing_and_relabelled_inputs_are_rejected(self):
        pool = rows()
        for bad in (pool[:-1], pool + pool[:1], pool[:-1] + [pool[-1] | {"meeting": "XX"}]):
            with self.assertRaises(ValueError):
                panel.allocation(bad)


class Receipts(unittest.TestCase):
    def test_preserves_scoring_and_all_denominators(self):
        refs, batches = observations()
        expected = analysis.compare(refs, batches)
        result = report.compare(refs, batches, None)
        self.assertEqual(result["all"], expected["all"])
        self.assertEqual(result["decision"], "advance")
        self.assertEqual(set(result["block"]), {"A", "B"})
        self.assertEqual(set(result["site"]), {"EN", "IN"})
        for arm in analysis.ARMS:
            self.assertEqual(result["all"][arm]["frames"], 4879)
            self.assertEqual(result["accounting"][arm]["windows"]["references"], 300)
            self.assertEqual(result["accounting"][arm]["natural_endpoints"]["unconsumed_samples"], 0)
            self.assertEqual(result["site"]["EN"][arm]["windows"], 18)
        self.assertFalse(result["promotion"])

    def test_terminated_unconsumed_endpoint_never_advances(self):
        refs, batches = observations()
        turn = batches[1]["primary"][0]["endpoints"][0]
        turn["trace"].update(status="cancelled", consumed=0)
        result = report.compare(refs, batches, None)
        captured = result["accounting"]["cadence"]["natural_endpoints"]
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(captured["interrupted"], 1)
        self.assertEqual(captured["never_consumed"], 1)
        self.assertEqual(captured["unconsumed_samples"], turn["stop"])
        self.assertEqual(result["all"]["cadence"]["counts"]["ref"], 300)

    def test_missing_and_abandoned_capture_charges_all_deletions(self):
        refs, batches = observations()
        row = batches[1]["primary"][0]
        turn = row["endpoints"].pop()
        turn["trace"].update(status="cancelled", consumed=PACKET)
        row["abandoned"].append(turn)
        row["unfinished"] = True
        n = row["counts"]["ref"]
        row["counts"].update(hyp=0, edits=n, deletions=n, empty=1, both=0, trailing_missing=n)
        row["positions"].update(matched=0, both=0)
        result = report.compare(refs, batches, None)
        values = result["accounting"]["cadence"]
        self.assertEqual(values["windows"]["missing_endpoint"], 1)
        self.assertEqual(values["windows"]["empty_output"], 1)
        self.assertEqual(values["windows"]["unfinished"], 1)
        self.assertEqual(values["abandoned_captures"]["partially_consumed"], 1)
        self.assertEqual(values["abandoned_captures"]["unconsumed_samples"], row["samples"] - PACKET)
        self.assertEqual(result["all"]["cadence"]["wer"], n / 300)
        self.assertEqual(result["decision"], "reject")
        row["counts"]["deletions"] = 0
        with self.assertRaises(ValueError):
            report.accounting([row])

    def test_failed_blank_endpoint_stays_in_latency_and_error_counts(self):
        refs, batches = observations()
        row = batches[1]["primary"][0]
        turn = row["endpoints"][0]
        turn["trace"]["status"] = "timeout"
        turn.update(fallback=1, lexical=0)
        row["calls"] = 1
        n = row["counts"]["ref"]
        row["counts"].update(hyp=0, edits=n, deletions=n, empty=1, both=0, trailing_missing=n)
        row["positions"].update(matched=0, both=0)
        result = report.compare(refs, batches, None)
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["all"]["cadence"]["endpoints"], 36)
        self.assertEqual(result["all"]["cadence"]["wer"], n / 300)
        self.assertEqual(result["accounting"]["cadence"]["natural_endpoints"]["blank"], 1)
        self.assertEqual(result["accounting"]["cadence"]["natural_endpoints"]["failed"], 1)
        self.assertEqual(result["all"]["cadence"]["calls"], 1)

    def test_mismatched_arrival_and_callback_clocks_are_rejected(self):
        row = observations()[1][0]["primary"][0]
        for key in ("endpoint", "recognition", "queue"):
            bad = deepcopy(row)
            bad["endpoints"][0]["ms"][key] += 0.01
            with self.assertRaises(ValueError):
                report.accounting([bad])

    def test_interrupted_endpoint_with_a_final_pass_cannot_advance(self):
        refs, batches = observations()
        batches[1]["primary"][0]["endpoints"][0]["trace"]["status"] = "cancelled"
        with self.assertRaisesRegex(ValueError, "Interrupted or incomplete"):
            report.compare(refs, batches, None)


class Isolation(unittest.TestCase):
    def test_scope_time_budget_and_identity_checks(self):
        now = datetime(2026, 1, 1, tzinfo=UTC)
        bounds = [now.isoformat(), (now + timedelta(seconds=60)).isoformat()]
        grant = {"stage": "register", "preregistration_sha256": "x", "approved_utc": bounds}
        self.assertEqual(protocol.validate_slot("register", grant, "x", now), bounds)
        for stage, identity, when in (
            ("prepare", "x", now), ("register", "y", now),
            ("register", "x", now - timedelta(seconds=1)), ("register", "x", now + timedelta(seconds=60)),
        ):
            with self.assertRaises(SystemExit):
                protocol.validate_slot(stage, grant, identity, when)
        bounds[1] = (now + timedelta(seconds=61)).isoformat()
        with self.assertRaises(SystemExit):
            protocol.validate_slot("register", grant, "x", now)

    def test_only_new_child_module_reaches_unmodified_supervisor(self):
        previous = run.resources.MODULE
        with patch.object(run, "SUPERVISE", side_effect=lambda *_: run.resources.MODULE):
            self.assertEqual(run.supervise(None, None, "paired", 0, "stock"), protocol.MODULE)
        self.assertEqual(run.resources.MODULE, previous)

    def test_missing_authorization_cannot_arm_a_stage(self):
        with patch.object(protocol, "ROOT") as root:
            root.__truediv__.return_value.is_file.return_value = False
            with self.assertRaises(SystemExit):
                protocol.slot("prepare")

    def test_interruption_marker_overrides_any_success_receipt(self):
        receipt = {"stage": "register", "grant": {}, "predecessor": None, "preregistration": "pin"}
        with (
            patch.object(run.source, "read", return_value=receipt),
            patch.object(protocol, "grant_for", return_value={}),
            patch.object(run.source, "digest", return_value="pin"),
            patch.object(run, "record") as path,
        ):
            path.return_value.exists.return_value = True
            with self.assertRaisesRegex(ValueError, "interrupted stage"):
                run.require_success("register")
