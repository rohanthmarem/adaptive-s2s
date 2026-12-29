from __future__ import annotations

import json
import unittest
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path

from scripts import decode_d18_shadow_contract as contract


def candidate():
    from scripts.decode_d18_shadow import Observer

    return Observer()


def capture(row):
    identity = dict(session="synthetic", turn=2, revision=0, pcm_sha256=contract.digest(["complete"]))
    values = row | identity
    return contract.Capture(**{k.name: values[k.name] for k in fields(contract.Capture)})


def projection(request, different=None):
    signatures = {key: contract.digest([key, key == different]) for key in contract.FIELDS}
    return contract.Projection.bind(request, signatures)


def replay(row, factory):
    observer = contract.attach(row["arm"], factory)
    if observer is None:
        return contract.compare(None, None, None)
    for samples, lines in row["native_partials"]:
        observer.partial(samples, (lines,) if isinstance(lines, str) else lines)
    wave = capture(row)
    ticket = observer.freeze(wave, row["tap_freeze_ms"], busy=row.get("busy", False))
    if row.get("partial_after_freeze"):
        observer.partial(row["received"], ("post",))
    if row.get("stopping_update"):
        samples, text = row["stopping_update"]
        observer.partial(samples, (text,), stopping=True)
    cancel = row.get("barge_ms")
    ready = row["tap_candidate_ready_ms"]
    if cancel is not None and cancel <= ready:
        observer.revoke()
    if ticket is not None and not row.get("no_completion"):
        observer.complete(projection(ticket), ready)
    if cancel is not None and ready < cancel <= row["tap_asr_return_ms"]:
        observer.revoke()
    if row.get("revoke"):
        observer.revoke()
    reference = contract.Request(replace(wave, **row.get("changed_capture", {})), row["final_text"])
    changed = row.get("different_bytes") if row["prompt_equal"] else "prompt_ids"
    authoritative = projection(reference, changed)
    due, shift = row["endpoint_due_ms"], row.get("stock_origin_shift_ms", 0)
    stock = contract.Arm(due + shift, row["stock_asr_return_ms"] + shift,
                         row.get("stock_count", 1), fallback=row.get("stock_fallback", False))
    tap = contract.Arm(due, row["tap_asr_return_ms"], row["natural_endpoints"], bool(row["abandoned"]),
                       row.get("unfinished", False), row["stream_status"] != "ok" or row["tick_source"] != "stream")
    pair = contract.Pair(stock, tap, row["tap_flush_start_ms"], row.get("reference_parity", True),
                         row.get("extra_asr_updates", 0), row["current"])
    return contract.compare(observer, pair, authoritative)


class ShadowCases(unittest.TestCase):
    factory = staticmethod(candidate)

    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(Path("tests/test_decode_d18_cases.json").read_bytes())
        cls.example = cls.cases["fixture"]
        cls.report = json.loads(Path("experiments/decode/d18/metadata.result.json").read_bytes())

    def run_case(self, **change):
        return replay(self.example | change, self.factory)

    def test_00_receipt_and_identity(self):
        panel = contract.Panel.from_receipt(self.report)
        self.assertEqual(panel.ordered, "a74c5fc1b085fb13c2feedc179f996f24dcb90d450d81efdde3c6258fcea8a78")
        self.assertEqual(panel.sorted_ids, "6ae7961efffba855a1b793747faeacbe39d0bd0452946c42c5f158e9fc08258a")
        self.assertEqual(panel.blocks, (
            "a12be663771c0213cb38d58b1d3e097e18fea11d88cbd8eae2110e7d361189be",
            "a685e9b0ce1fef3db2816a0c11b85c0f2c2c5fecebc20679475f2ce58c2df2aa",
        ))
        with self.assertRaises(ValueError):
            panel.summarize([(contract.digest(i), contract.Credit("abstain")) for i in range(24)])
        for name, value in (("passed", False), ("phase", "synthetic"), ("stop", {}), ("catalog_opens", 2)):
            with self.assertRaises(ValueError):
                contract.Panel.from_receipt(self.report | {name: value})
        changed = deepcopy(self.report)
        changed["counts"]["exposure"]["prior_witness_overlaps"] = 1
        with self.assertRaises(ValueError):
            contract.Panel.from_receipt(changed)

    def test_01_stock_has_no_observer_or_submission(self):
        self.assertIsNone(contract.attach("stock", lambda: self.fail("unexpected observer")))
        self.assertEqual(self.run_case(arm="stock"), contract.Credit("no_observer"))
        self.assertEqual(replay(self.example, None), contract.Credit("no_observer"))

    def test_02_positive_overlap(self):
        self.observation = self.run_case()
        self.assertEqual(self.observation, contract.Credit("match", 70, 80, 100))

    def test_03_all_frozen_vectors(self):
        self.assertEqual(len(self.cases["cases"]), 38)
        for case in self.cases["cases"]:
            actual = self.run_case(**case["set"])
            self.assertEqual([actual.reason, actual.capped_ms], case["expect"], case["case"])
            if actual.reason in contract.ZERO_REASONS:
                self.assertEqual((actual.raw_ms, actual.upper_ms), (0, 0))

    def test_04_clock_origins_and_scaled_upper_bound(self):
        for shift in (0, 1500, -2500):
            self.assertEqual(self.run_case(stock_origin_shift_ms=shift), contract.Credit("match", 70, 80, 100))
        self.assertEqual(self.run_case(tap_asr_return_ms=3075), contract.Credit("match", 55, 65, 55))
        self.assertEqual(self.run_case(tap_candidate_ready_ms=3140), contract.Credit("late", 0, 80, 0))
        self.assertEqual(self.run_case(stock_asr_return_ms=3019), contract.Credit("late", 0, 9, 100))
        self.assertEqual(self.run_case(stock_asr_return_ms=3009), contract.Credit("late", 0, 0, 100))
        for override in (
            {"tap_candidate_ready_ms": 3009}, {"tap_freeze_ms": 3000},
            {"tap_asr_return_ms": 3009}, {"stock_asr_return_ms": 3000}, {"tap_flush_start_ms": float("nan")},
        ):
            self.assertEqual(self.run_case(**override), contract.Credit("invalid_study"))

    def test_05_stability_and_nonstopping_only(self):
        lines = [[20000, ["  one ", " two  "]]]
        self.assertEqual(self.run_case(native_partials=lines), contract.Credit("match", 70, 80, 100))
        self.assertEqual(self.run_case(native_partials=lines + [[22000, "  "]]), contract.Credit("abstain"))
        self.assertEqual(self.run_case(native_partials=lines + [[18000, "one two"]]), contract.Credit("invalid_study"))
        self.assertEqual(self.run_case(stopping_update=[34496, "changed"]), contract.Credit("match", 70, 80, 100))
        self.assertEqual(self.run_case(busy=True), contract.Credit("abstain"))
        self.assertEqual(self.run_case(no_completion=True), contract.Credit("unfinished"))
        self.assertEqual(self.run_case(stock_count=0), contract.Credit("missing"))
        self.assertEqual(self.run_case(stock_count=2), contract.Credit("split"))
        self.assertEqual(self.run_case(stock_fallback=True), contract.Credit("fallback"))

    def test_06_reject_each_changed_input(self):
        for key in contract.FIELDS:
            self.assertEqual(self.run_case(different_bytes=key), contract.Credit("changed"), key)
        for changes in (
            {"turn": 3}, {"revision": 1}, {"session": "other"}, {"pcm_sha256": contract.digest("tail")},
            {"capture_start": self.example["capture_start"] + 1}, {"endpoint_stop": self.example["endpoint_stop"] + 1},
        ):
            self.assertEqual(self.run_case(changed_capture=changes), contract.Credit("changed"))
        with self.assertRaises(ValueError):
            contract.Projection.bind(contract.Request(capture(self.example), "one"), {})

    def test_07_no_future_or_misaligned_input(self):
        for changes in (
            {"slots": 8}, {"ignored_tail": 1215}, {"slot_width": 771}, {"rate_hz": 8000},
            {"full_ticks": 25}, {"tick_samples": 1290}, {"frame_samples": 256},
            {"capture_start": -1}, {"sample_origin": 1}, {"consumed": 34497},
        ):
            self.assertEqual(self.run_case(**changes), contract.Credit("invalid_study"))
        self.assertEqual(self.run_case(revoke=True), contract.Credit("revoked"))

    def test_08_single_dispatch_and_cancellation(self):
        observer = self.factory()
        wave = capture(self.example)
        observer.partial(16384, ("one",))
        observer.partial(32768, ("one", "two"))
        request = observer.freeze(wave, 3010)
        self.assertEqual(request, contract.Request(wave, "one two"))
        self.assertIsNone(observer.freeze(wave, 3011))
        self.assertEqual(observer.submissions, 1)
        observer.revoke()
        observer.complete(projection(request), 3020)
        self.assertIsNone(observer.candidate)
        self.assertEqual(observer.submissions, 1)

    def test_09_median_includes_every_window(self):
        ids = [contract.digest(i) for i in range(24)]
        panel = contract.Panel(contract.digest(ids), contract.digest(sorted(ids)),
                               (contract.digest(ids[:12]), contract.digest(ids[12:])))
        zero = contract.Credit("abstain")
        for positives, expected, upper in ((11, 0, 0), (12, 35, 40), (13, 70, 80)):
            outcomes = [contract.Credit("match", 70, 80, 100)] * positives + [zero] * (24 - positives)
            pairs = list(zip(ids, outcomes, strict=True))
            report = panel.summarize(pairs)
            self.assertEqual(report["median_credit_ms"], expected)
            self.assertEqual(report["median_zero_cost_upper_ms"], upper)
            self.assertEqual(report["windows"], 24)
            self.assertFalse(report["promotion"])
            self.assertEqual(report["upper_allows_50ms"], positives >= 13)
            self.assertEqual(report["credit_reaches_50ms"], positives >= 13)
        boundary = [contract.Credit("match", 100, 110, 100)] * 12 + [zero] * 12
        edge = panel.summarize(list(zip(ids, boundary, strict=True)))
        self.assertEqual(edge["median_credit_ms"], 50)
        self.assertTrue(edge["credit_reaches_50ms"])
        for invalid in (pairs[:-1], pairs[::-1], pairs[1:] + pairs[-1:]):
            with self.assertRaises(ValueError):
                panel.summarize(invalid)
        bad = pairs[1:] + [(ids[0], contract.Credit("invalid_study"))]
        self.assertTrue(panel.summarize(bad[-1:] + bad[:-1])["invalid_study"])
        for name in contract.ZERO_REASONS:
            with self.assertRaises(ValueError):
                contract.Credit(name, 0, 1, 0)
