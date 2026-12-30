from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.decode_d55 import encoded, sha
from scripts.decode_d60 import CAP, TARGET_NS, aggregate, candidate, opportunity, project
from scripts.decode_d60.owner import FIXTURES, ROOT, protocol, publish, read
from scripts.decode_d60.owner import reference, reference_row, registration, screen

MS = 1_000_000
ORIGIN = 20_000_000_000


def synthetic(keys=None, *, last=None, status="accepted"):
    fixture = read(FIXTURES)["relative_to_scheduled_eof_ms"]
    eof = ORIGIN + fixture["duration"] * MS
    n = fixture["duration"] * 16
    times = fixture["published"]
    if last is not None:
        times[-2] = last
    watermarks = [m * 16 for m in fixture["watermarks"]]
    packets = [dict(samples=m, score=sha(b"score"), listener=eof + t * MS, due=ORIGIN + m * 62500)
               for m, t in zip(watermarks, fixture["listener"], strict=True)]
    packets.append(dict(samples=n, due=eof, score=None))
    updates = []
    if keys is None:
        keys = [[], [], ["new"], ["new"]]
    for i, (m, t, words) in enumerate(zip([*watermarks, n], times, keys, strict=True), 1):
        stop = i == len(keys)
        updates.append(dict(sequence=i, samples=m, published=eof + t * MS, stop=stop,
                            lines=[[sha(word.encode()), stop] for word in words]))
    reply = {k: eof + fixture[k] * MS for k in ("request", "decision", "issue", "complete")}
    width = fixture["step_width"] * MS
    starts = [reply["request"] + i * width for i in range(fixture["step_count"])]
    reply.update(steps=[[t, t + width] for t in starts], frames=[], releases=[])
    if status == "accepted":
        reply.update(releases=[eof + fixture["release"] * MS], frames=[24000])
    return dict(origin=ORIGIN, samples=n, sealed=eof + fixture["sealed"] * MS, packets=packets,
                updates=updates, identity={"status": status}, reply=reply)


def panel():
    statuses = ("accepted", "repeated_trigram", "incomplete", "repeated_trigram")
    return [synthetic(status=statuses[slot]) | dict(slot=slot, arm=arm)
            for slot, arm in protocol()["primary"]["order"]]


def warm():
    row = dict(offer_after=34, ns=dict(end_to_ready=1350, request_to_ready=1150, request_to_first_id=10,
                                      request_to_private_pcm=1140, end_to_decision=900,
                                      request_to_decision=700, first_issued=340))
    evidence = {"voice": {"graph": {"steps_ns": [[i * 10, i * 10 + 10] for i in range(69)]}}}
    return row, evidence


class PublicationTests(TestCase):
    def test_registered_replacements_and_zero_credit(self):
        for case in read(FIXTURES)["cases"]:
            with self.subTest(case=case):
                row = synthetic(case["keys"], last=case.get("last"))
                start, counts = candidate(row)
                expected = case["start"]
                if expected is not None:
                    expected = row["packets"][-1]["due"] + expected * MS
                self.assertEqual(start, expected)
                self.assertEqual(counts["opened"], case["opened"])
                self.assertEqual(counts["revoked"], case["revoked"])
                self.assertEqual(counts["reopened"], max(0, case["opened"] - 1))
                self.assertEqual(opportunity(row)[2]["floor"], case["floor"] * MS)

    def test_wait_for_listener_at_same_watermark(self):
        row = synthetic()
        row["packets"][-2]["listener"] = row["packets"][-1]["due"] - 15 * MS
        self.assertEqual(candidate(row)[0], row["packets"][-2]["listener"])
        self.assertEqual(opportunity(row)[2]["floor"], 1236 * MS)

    def test_late_listener_cannot_open(self):
        row = synthetic()
        row["packets"][-2]["listener"] = row["sealed"]
        self.assertIsNone(candidate(row)[0])
        self.assertEqual(opportunity(row)[1], "zero_no_opening")

    def test_pending_cue_revoked_at_publication(self):
        row = synthetic([[], ["old"], ["new"], ["new"]])
        row["packets"][1]["listener"] = row["updates"][2]["published"]
        row["packets"][2]["listener"] = row["updates"][2]["published"] + MS
        start, counts = candidate(row)
        self.assertEqual((start, counts["opened"]), (row["packets"][2]["listener"], 1))

    def test_late_revision_revokes_even_if_stop_returns_to_prior_key(self):
        row = synthetic([["a"], ["a"], ["b"], ["a"]], last=20)
        _, outcome, clocks = opportunity(row)
        self.assertEqual(outcome, "zero_revision")
        self.assertEqual(clocks["gain_upper"], 0)

    def test_line_order_and_boundaries_are_identity(self):
        for final in (["b", "a"], ["ab"], ["a", "b", ""]):
            row = synthetic([[], [], ["a", "b"], final])
            self.assertEqual(opportunity(row)[1], "zero_revision")

    def test_terminal_does_not_create_an_opportunity(self):
        row = synthetic([[], [], [], ["stop"]])
        self.assertEqual(candidate(row)[1]["opened"], 0)
        self.assertEqual(opportunity(row)[2]["gain_upper"], 0)

    def test_unscored_last_packet_only_invalidates(self):
        row = synthetic([[], ["old"], ["new"], ["new"]], last=50)
        row["updates"][-2]["samples"] = row["samples"]
        self.assertEqual(candidate(row)[1]["opened"], 1)
        self.assertEqual(opportunity(row)[1], "zero_revision")

    def test_malformed_eligibility_is_corruption(self):
        for field, value in (("sequence", 4), ("stop", True), ("published", 0),
                             ("lines", [["bad", False]]), ("lines", [[sha(b"text"), True]])):
            row = synthetic()
            row["updates"][2][field] = value
            with self.assertRaises(ValueError):
                candidate(row)
        row = synthetic()
        row["packets"][1]["score"] = None
        with self.assertRaises(ValueError):
            candidate(row)


class ClockTests(TestCase):
    def test_credit_includes_first_step_and_stops_at_28(self):
        clocks = opportunity(synthetic())[2]
        self.assertEqual(clocks["available_lead"], 300 * MS)
        self.assertEqual(clocks["credit"], 280 * MS)
        self.assertEqual(clocks["credit_cap"], 280 * MS)
        self.assertEqual(clocks["gain_upper"], 280 * MS)
        self.assertEqual(clocks["target_margin"], 29 * MS)

    def test_short_reply_uses_actual_last_step(self):
        row = synthetic()
        row["reply"]["steps"] = row["reply"]["steps"][:3]
        self.assertEqual(opportunity(row)[2]["credit_cap"], 30 * MS)

    def test_release_preserves_overhead_and_never_shifts_voice_before_request(self):
        self.assertEqual(project(200, 600, 240, 800, 805, 280), 765)
        self.assertEqual(project(200, 750, 300, 700, 761, 280), 611)
        self.assertEqual(project(200, 750, 300, 700, 761, 0), 761)

    def test_threshold_is_strict_and_origin_is_scheduled_eof(self):
        self.assertEqual(opportunity(synthetic(last=-51))[2]["floor"], TARGET_NS)
        self.assertEqual(opportunity(synthetic(last=-51))[1], "conditional_miss")
        self.assertEqual(opportunity(synthetic(last=-52))[1], "conditional_under_target")
        self.assertEqual(opportunity(synthetic())[2]["actual"], 1451 * MS)

    def test_reject_corrupt_clocks_and_empty_accepted_reply(self):
        for timeline in ((200, 700, 240, 800, 799, 5), (200, 700, 100, 800, 810, 5),
                         (200, 700, 300, 800, 810, 501), (200, 700, 300, 800, 810, True)):
            with self.assertRaises(ValueError):
                project(*timeline)
        row = synthetic()
        row["reply"]["steps"].clear()
        with self.assertRaises(ValueError):
            opportunity(row)

    def test_decline_never_contributes_audio_latency(self):
        row = synthetic(status="incomplete")
        self.assertEqual(opportunity(row)[1:], ("zero_decline", {"gain_upper": 0}))
        row["reply"]["releases"].append(1)
        with self.assertRaises(ValueError):
            opportunity(row)


class ReportingTests(TestCase):
    def test_every_path_and_both_arms_required(self):
        rows = panel()
        result = aggregate(rows)
        self.assertEqual(result["decision"], "optimistic_only")
        total = result["groups"]["all"]
        self.assertEqual((total["all_paths"], total["accepted"], total["zero_credit"]), (8, 2, 6))
        self.assertEqual(total["declines_by_reason"], {"repeated_trigram": 4, "incomplete": 2})
        self.assertEqual((total["ns"]["gain_upper"]["n"], total["ns"]["actual"]["n"]), (8, 2))
        self.assertEqual(total["ns"]["accepted_gain_upper"]["n"], 2)
        self.assertEqual(total["outcomes"]["zero_revision"], 0)
        self.assertIsNone(result["groups"]["warm"]["ns"]["floor"]["p50"])
        self.assertEqual(result["groups"]["listen"]["under_target"], 1)
        self.assertNotIn(sha(b"new").encode(), encoded(result))
        rows[0]["updates"][-1]["lines"] = [[sha(b"revised"), True]]
        self.assertEqual(aggregate(rows)["decision"], "veto")

    def test_one_conditional_miss_vetoes(self):
        rows = panel()
        rows[1]["updates"][2]["published"] = rows[1]["sealed"] - 11 * MS
        self.assertEqual(aggregate(rows)["decision"], "veto")

    def test_no_accepted_denominator_is_not_a_pass(self):
        rows = panel()
        for row in rows[:2]:
            row.update(synthetic(status="incomplete"))
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_historical_reference_uses_relative_steps_once(self):
        row, trace = warm()
        self.assertEqual(reference_row(row, trace), dict(
            actual=1350, decision=900, instant_input=1150, instant_input_and_first_ID=1140,
            full_28_ID_credit_floor=1070))
        row["ns"]["first_issued"] = 339
        with self.assertRaises(ValueError):
            reference_row(row, trace)

    def test_warm_pairs_exclude_first_and_do_not_affect_primary(self):
        spec = protocol()["reference"]
        rows, evidence = [], [{}]
        for i, variant in enumerate(spec["order"][1:], 1):
            row, trace = warm()
            rows.append(dict(row, index=i, variant=variant))
            evidence.append(dict(trace, index=i, variant=variant))
        actual = {arm + "_ns": [1350] * 4 for arm in ("control", "tiles")}
        fixture = dict(study="D56", matched=True, order=spec["order"], evidence=evidence,
                       summary=dict(warm=rows, actual=actual))
        result = reference(fixture, spec)
        self.assertEqual(result["tiles"]["actual"]["n"], 4)
        self.assertFalse(result["decision_input"] or result["eligibility_assessed"] or result["pooled"])
        evidence[1]["index"] = 2
        with self.assertRaises(ValueError):
            reference(fixture, spec)

    def test_publication_is_immutable_and_replayable(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "aggregate.json"
            value = aggregate(panel())
            digest = publish(value, path, False)
            self.assertEqual(digest, publish(value, path, True))
            self.assertEqual(digest, publish(value, path, False))
            with self.assertRaises(ValueError):
                publish({"decision": "changed"}, path, False)
            self.assertEqual(digest, sha(path.read_bytes()))

    def test_registered_source_and_parameters(self):
        self.assertEqual(len(registration()), 64)
        self.assertEqual((CAP, TARGET_NS), (28, 1_200_000_000))

    def test_other_cohorts_caps_and_unpinned_receipts_fail_before_event_access(self):
        root = ROOT / protocol()["primary"]["directory"]
        with self.assertRaisesRegex(ValueError, "primary only"):
            screen({}, root.with_name("stress"))
        with self.assertRaisesRegex(ValueError, "primary only"):
            screen({}, root, cap=29)
        with self.assertRaisesRegex(ValueError, "unverified receipt"):
            screen({"data": {}}, root)
