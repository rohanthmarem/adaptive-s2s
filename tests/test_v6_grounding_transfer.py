from __future__ import annotations

import json
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounding_transfer as panel
from scripts import v6_grounding_transfer_run as run


class PublicTests(unittest.TestCase):
    def test_opaque_canonical_history_list(self):
        rows = sorted(["A changed plan.", "Nothing agreed."], key=panel.identity)
        packet = b"".join(panel.encoded({"prior": row}) for row in rows)
        self.assertEqual(panel.visible(packet, size=2), tuple(rows))
        for bad in (
            packet[:-1], packet + packet, panel.encoded({"prior": rows[0]}) * 2,
            b"".join(reversed(packet.splitlines(keepends=True))),
            panel.encoded({"prior": rows[0], "answer": 0}) + packet.splitlines(keepends=True)[-1],
        ):
            with self.assertRaises(ValueError):
                panel.visible(bad, size=2)
        for text in ("", "a\nb", "a   b", "  leading", "a <|message|>", "[Private]", "x " * 192 + "x"):
            with self.assertRaises(ValueError):
                panel.visible(panel.encoded({"prior": text}), size=1)
        with self.assertRaises(ValueError):
            panel.visible(b'{"prior":"a","prior":"b"}' + b"\n", size=1)

    def test_schedule_is_balanced_without_changing_columns(self):
        schedules = np.array([panel.order(i) for i in range(18)])
        for row in schedules:
            self.assertEqual(sorted(row), list(range(9)))
        for column in schedules.T:
            np.testing.assert_array_equal(np.bincount(column), np.full(9, 2))

    def test_storage_under_frozen_archive_limit(self):
        self.assertEqual(set(panel.layout(4608)), set(panel.FIELDS))
        size = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize for dtype, shape in panel.layout(4608).values())
        self.assertLess(size, 31 * 1024**2)

    def test_input_gate_requires_full_exclusion_receipt_but_no_answer_file(self):
        rows = tuple(sorted((f"Trial {i}." for i in range(4608)), key=panel.identity))
        packet = b"".join(panel.encoded({"prior": prior}) for prior in rows)
        inventory = {
            "histories": 4608, "forms": 192, "eligible_tasks": 48, "full_minimal_pairs": 1728,
            "training_histories": 768, "topics": 24, "styles": 12, "signed": 9216, "factual": 2304,
            "neither": 2304, "eligible_identifiers": 365, "new_identifiers": 48, "identifier_reuse": False,
            "training_history_overlap": 0, "training_identifier_overlap": 0, "training_task_overlap": 0,
            "new_forms_in_old_judge": 0,
        }
        sealed = {
            "public": panel.digest(packet), "inventory": inventory, "binding": {"phase": "mock"},
            "peak_rss_bytes": 1, "seconds": 1.0, "numpy": np.__version__,
        }
        with TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp).resolve()
            stack.enter_context(patch.multiple(
                run, PUBLIC=root / "visible.jsonl", INPUT=root / "lock.json", KEY=None, PROSE=None,
            ))
            stack.enter_context(patch.object(run, "preflight", return_value=sealed["binding"]))
            stack.enter_context(patch.object(run, "sha", side_effect=run.digest))
            stack.enter_context(patch.object(run, "committed", side_effect=lambda p: json.loads(p.read_bytes())))
            run.PUBLIC.write_bytes(packet)
            run.INPUT.write_text(json.dumps(sealed))
            self.assertEqual(run.public_inputs()[1], rows)
            inventory["training_identifier_overlap"] = 1
            run.INPUT.write_text(json.dumps(sealed))
            with self.assertRaisesRegex(ValueError, "exclusion proof"):
                run.public_inputs()
            inventory["training_identifier_overlap"] = 0
            run.INPUT.write_text(json.dumps(sealed))
            run.PUBLIC.write_bytes(packet.replace(b"Trial", b"Other"))
            with self.assertRaisesRegex(ValueError, "visible"):
                run.public_inputs()


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(decoder=SimpleNamespace(vocabulary=(*panel.surface.SPECIAL, "=Hello")))
        self.gates = {
            "true": SimpleNamespace(permits=lambda _: True),
            "permuted": SimpleNamespace(permits=lambda _: False),
        }
        self.rows = ("A sample.", "Another example.")
        self.sample = panel.surface.Reply("Hello", True, (), (5, 0), (-1, -1), (1, 2, 3))
        self.silent = panel.surface.Reply("", True, (), (0,), (-1,), (2, 4, 6))
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.plain = stack.enter_context(patch.object(panel.span, "forecast", return_value=self.sample))
        self.gated = stack.enter_context(patch.object(
            panel.evidence, "generate",
            side_effect=lambda state, gate, text, arm, sign: self.sample if gate.permits(text) else self.silent,
        ))

    def test_original_calls_and_signed_and_zero_paths(self):
        arrays = panel.predict(self.state, self.gates, self.rows)
        self.assertEqual(self.plain.call_count, 6)
        self.assertEqual(self.gated.call_count, 12)
        for prior in self.rows:
            for sign, arm in ((-1, "span"), (1, "span"), (0, "no_action")):
                self.plain.assert_any_call(self.state, prior, arm, sign)
                for gate in self.gates.values():
                    self.gated.assert_any_call(self.state, gate, prior, arm, sign)
        decoded = list(panel.decoded(self.state, self.gates, self.rows, arrays, replay=True))
        self.assertEqual(self.gated.call_count, 24)
        self.assertEqual(self.plain.call_count, 12)
        for row in decoded:
            self.assertEqual(set(row), set(panel.SLOTS))
            for sign in (-1, 0, 1):
                self.assertEqual(row["plain", sign], self.sample)
                self.assertEqual(row["supported", sign], self.sample)
                self.assertEqual(row["placebo", sign], self.silent)
        self.assertEqual(panel.clocks(arrays)["placebo_0"]["complete"]["p95"], 6)
        with self.assertRaises(ValueError):
            panel.reply(self.state, self.gates, self.rows[0], "plain", True)

    def test_corrupt_capture_and_gate_stops(self):
        arrays = panel.predict(self.state, self.gates, self.rows)
        for key, index, value in (
            ("permitted", (0, 1), True), ("operations", (1, 2, 0), 99), ("sources", (1, 1, 0), 0),
            ("timing_ns", (1, 5, 0), 0), ("selected", (0, 1, 1), True),
            ("text_sha256", (0, 2, 0), int(arrays["text_sha256"][0, 2, 0]) ^ 1),
        ):
            changed = {**arrays, key: arrays[key].copy()}
            changed[key][index] = value
            with self.subTest(column=key), self.assertRaises(ValueError):
                list(panel.decoded(self.state, self.gates, self.rows, changed))
        with self.assertRaises(ValueError):
            panel.validate(arrays | {"labels": np.zeros(2)}, 2)
        with self.assertRaises(ValueError):
            panel.validate(arrays | {"permitted": arrays["permitted"].astype(np.uint8)}, 2)

    def test_prediction_replay_rejects_changed_generation_but_allows_new_timing(self):
        arrays = panel.predict(self.state, self.gates, self.rows)
        self.plain.return_value = replace(self.sample, timings_ns=(10, 11, 12))
        self.assertEqual(len(list(panel.decoded(self.state, self.gates, self.rows, arrays, replay=True))), 2)
        self.plain.return_value = self.silent
        with self.assertRaises(ValueError):
            list(panel.decoded(self.state, self.gates, self.rows, arrays, replay=True))

    def test_veto_with_any_evidence_and_permit_with_change_are_rejected(self):
        row = {slot: self.sample for slot in panel.SLOTS}
        for sign in (-1, 1, 0):
            row["placebo", sign] = replace(self.sample, selected=(0,))
        with self.assertRaises(ValueError):
            panel._check(row, (True, False))
        with self.assertRaises(ValueError):
            panel._check({slot: self.sample for slot in panel.SLOTS} | {("supported", 0): self.silent}, (True, True))

    def test_blind_archive_and_replay_do_not_consult_author_or_key(self):
        with TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp).resolve()
            stack.enter_context(patch.multiple(
                run, CAPTURE=root / "capture.npz", PRED=root / "predict.json", VERIFY=root / "verify.json",
                SCORE=root / "score.json", KEY=None, PROSE=None,
            ))
            stack.enter_context(patch.object(panel, "COUNT", len(self.rows)))
            stack.enter_context(patch.object(run, "public_inputs", return_value=({"stage": "toy"}, self.rows)))
            stack.enter_context(patch.object(run, "load", return_value=(self.state, self.gates)))
            stack.enter_context(patch.object(run, "committed", side_effect=lambda p: json.loads(p.read_bytes())))
            stack.enter_context(patch.object(run, "sha", side_effect=run.digest))
            stack.enter_context(patch.object(run, "_unchanged"))
            author = stack.enter_context(patch.object(run, "_author", side_effect=AssertionError("premature join")))
            self.assertEqual(run.predict()["replies"], 18)
            with self.assertRaises(FileExistsError):
                run.predict()
            with self.assertRaisesRegex(ValueError, "blind replay"):
                run.grade(replay=False)
            self.assertEqual(run.verify()["replayed"], 18)
            proof, priors, arrays = run.verified()
            self.assertEqual(proof["verified"], run.digest(run.VERIFY))
            self.assertEqual(priors, self.rows)
            self.assertEqual(arrays["permitted"].shape, (2, 2))
            author.assert_not_called()
            record = json.loads(run.VERIFY.read_bytes())
            record["replayed"] -= 1
            run.VERIFY.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Unverified"):
                run.rederive()
            author.assert_not_called()
