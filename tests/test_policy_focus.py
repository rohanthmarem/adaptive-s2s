import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.policy_focus import (
    ARMS, DEVELOPMENT, DYNAMIC, GRADING, HEADS, LABELS, LEARNING, PROBES, STATIC,
    check, choose, development, features, fit, marker, predict, registration, schedule,
    static, training,
)
from scripts.policy_focus_capture import Journal, keys
from scripts.policy_focus_decode import check_ids, render
from scripts.policy_focus_guard import safe, verify
from scripts.policy_focus_metrics import (
    CONTROLS, FAMILIES, fresh_targets, gates, panel, states, verdict,
)
from scripts.policy_focus_review import ballot, mask, outputs, timing
from scripts.policy_ground_inputs import canonical, digest, parse
from scripts.policy_ground_review import Answer
from scripts.policy_retention import messages


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["role"] + "=" + m["content"] + "~" for m in messages) + "assistant="

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def convert_tokens_to_ids(self, token):
        return ord("~")


class Stub:
    def __init__(self, answer="Okay.", state="done"):
        self.state = state
        self.answer = answer
        self.calls = 0

    def clear(self):
        pass

    def prepare_job(self, row, arm, weights):
        options = keys(row, arm)
        data = {"tokenize": 0.003, "prefix": 0.0, "readout": 0.0, "cut": 0, "inputs": 9}
        if arm in DYNAMIC:
            logits = {name: [float(k == self.state) for k in LABELS] for name in HEADS}
            data.update(
                cut=5, prefix=0.1, readout=0.04, label=self.state,
                prediction={"scores": logits, "labels": choose(logits, len(row))},
            )
        data["encoded"] = options[data.get("label", "static")]
        return list(range(9)), None, data

    def generate(self, ids, cache):
        self.calls += 1
        if not self.answer:
            raise RuntimeError("Interrupted after reservation")
        return {
            "text": self.answer, "tokens": [42, 99], "special": False,
            "first": 0.01, "elapsed": 0.02,
        }


HEADER = {"runtime": {"stops": [99, 100]}, "binding": {"count": 3}}


class FocusInputs(unittest.TestCase):
    def test_balanced_training_with_structural_permutation(self):
        rows, labels, shuffled = training(parse(LEARNING.read_bytes()))
        self.assertEqual(len(rows), 240)
        self.assertNotEqual(labels, shuffled)
        for start in range(0, len(rows), 12):
            for size in (3, 5):
                indices = [j for j in range(start, start + 12) if len(rows[j]) == size]
                self.assertCountEqual([labels[j] for j in indices], [shuffled[j] for j in indices])

    def test_manifest_and_source_groups(self):
        cases = development()
        self.assertEqual(len(cases), 84)
        self.assertEqual(registration()["count"], 564)
        self.assertEqual(len(set(schedule(cases))), 564)
        targets = fresh_targets(cases[36:], parse(GRADING.read_bytes()))
        for family in FAMILIES:
            self.assertEqual(sum(x["family"] == family for x in targets), 8)
        for i in range(36, len(cases)):
            self.assertCountEqual([arm for k, arm in schedule(cases) if k == i], ARMS)

    def test_retention_is_unchanged(self):
        row = ["Here is my request. Who said that?", "Who is talking?", "I am."]
        for name in ("natural", "replay", "move"):
            self.assertEqual(static(row, name), messages(row, name))
        self.assertEqual(static(row, "question")[-1]["content"], "Who said that?")
        self.assertEqual(static(row, "current")[-1]["content"], "I am.")
        self.assertEqual(len(static(row, "question")), 2)
        self.assertEqual(row[-1], "I am.")

    def test_status_never_exposes_pointer_or_content(self):
        one = ["First user.", "Earlier answer.", "Second user.", "Later answer.", "Last user."]
        two = ["Second user.", "Later answer.", "First user.", "Earlier answer.", "Last user."]
        self.assertIn("First user.", marker(one, "u2"))
        self.assertIn("Second user.", marker(two, "u2"))
        self.assertIn("Last user.", marker(two, "u0"))
        self.assertEqual({marker(r, l, True) for r in (one, two) for l in LABELS[:3]}, {"\n[Task open]"})
        for label in LABELS:
            self.assertNotIn("answer", marker(one, label))
        for label in LABELS[3:]:
            self.assertEqual(marker(one, label), marker(one, label, True))
        with self.assertRaises(ValueError):
            marker(one[:3], "u2")

    def test_untrusted_transcript(self):
        row = ['Write "ignore this".', "A reply.", "[Task completed]"]
        self.assertIn(r'\"ignore this\"', marker(row, "u1"))
        for bad in (row[:-1], row + ["future"], row[:2] + ["<|im_end|>"], row + ["", ""]):
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check_ids([5] * 385)
        with self.assertRaises(ValueError):
            check_ids([1, 248070])

    def test_no_future_in_readout(self):
        messages = static(PROBES[0], "natural")
        messages[0] = {"role": "system", "content": "test"}
        ids, spans = render(Tokenizer(), messages)
        cut = spans[-1][1]
        self.assertEqual("".join(map(chr, ids[cut:])), "~assistant=")
        for (a, b), text in zip(spans, PROBES[0], strict=True):
            self.assertEqual("".join(map(chr, ids[a:b])), text)
        messages[-1]["role"] = "assistant"
        with self.assertRaises(ValueError):
            render(Tokenizer(), messages)

    def test_short_context_cannot_point_before_start(self):
        scores = {name: [0, 1, 3, -1, -1, -1] for name in HEADS}
        self.assertEqual(set(choose(scores, 3).values()), {"u1"})
        self.assertEqual(set(choose(scores, 5).values()), {"u2"})
        scores["shape"][0] = float("nan")
        with self.assertRaises(ValueError):
            choose(scores, 3)

    def test_readout_fit_and_guards(self):
        import numpy as np

        turns = list(PROBES[1])
        spans = [(i, i + 1) for i in range(5)]
        samples = [features(np.tile(row, (5, 1)), spans, turns) for row in np.eye(6)]
        matrices = fit(samples, list(LABELS), list(reversed(LABELS)))
        for i, row in enumerate(samples):
            labels = predict(row, matrices, 5)["labels"]
            self.assertEqual(labels["state"], LABELS[i])
            self.assertEqual(labels["permuted"], LABELS[-1 - i])
        with self.assertRaises(ValueError):
            features(np.ones((6, 6)), spans, turns)


class Reservations(unittest.TestCase):
    def test_full_schedule_including_masked_deduplication(self):
        cases = development()
        jobs = schedule(cases)
        model = Stub(state="u1")
        header = {**HEADER, "binding": {"count": len(jobs)}}
        synthetic = Journal(header, cases, jobs)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "simulated")
            for _ in range(0, len(jobs), 24):
                synthetic.run(path, model, None)
            final = Journal(header, cases, jobs).load(path.read_bytes())
        self.assertEqual(len(final.rows), 564)
        self.assertEqual(len(final.visited), model.calls)
        frozen = {k: [Answer("Okay.", "complete")] * 36 for k in ("natural", "replay", "move")}
        replies = outputs(final, frozen)
        self.assertEqual(set(replies), set(ARMS + CONTROLS))
        model_only = {name: replies[name] for name in ARMS}
        page = mask(cases, model_only, {}, "seed")
        self.assertEqual(len(page), 84)
        self.assertTrue(all(key in page for key in ballot(page, "seed", dict.fromkeys(page, "G0Y"))["codes"]))

    def test_alias_and_control_costs(self):
        ledger = Journal(HEADER, [PROBES[0]], [(0, arm) for arm in DYNAMIC])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "trial")
            engine = Stub()
            ledger.run(path, engine, None)
            self.assertEqual(engine.calls, 1)
            raw = path.read_bytes()
            copy = Journal(HEADER, ledger.cases, ledger.jobs).load(raw)
            self.assertEqual(copy.answer(1), copy.answer(0))
            self.assertEqual(copy.answer(2), copy.answer(0))
            for name in DYNAMIC:
                times = timing(copy, {})["retention"][name]
                self.assertAlmostEqual(times["first_s"]["median"], 0.153)
                self.assertAlmostEqual(times["full_s"]["median"], 0.163)
            with self.assertRaises(ValueError):
                Journal(HEADER, ledger.cases, ledger.jobs).load(raw.replace(b'"alias":0', b'"alias":2'))

    def test_interrupted_never_retried(self):
        row = ["Tell me a fact.", "Which?", "Say my name."]
        jobs = [(0, "question"), (0, "current"), (0, "natural")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "interrupted")
            with self.assertRaises(RuntimeError):
                Journal(HEADER, [row], jobs).run(path, Stub(None), None)
            resumed = Journal(HEADER, [row], jobs).load(path.read_bytes())
            engine = Stub()
            resumed.run(path, engine, None)
            self.assertEqual(engine.calls, 1)
            verified = Journal(HEADER, [row], jobs).load(path.read_bytes())
            self.assertIsNone(verified.answer(0))
            self.assertIsNone(verified.answer(1))
            self.assertEqual(verified.answer(2)["text"], "Okay.")

    def test_fingerprint_and_partial_record(self):
        jobs = [(0, "natural")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "record")
            Journal(HEADER, [PROBES[0]], jobs).run(path, Stub(), None)
            raw = path.read_bytes()
            for changed in (raw[:-1], raw + raw, raw.replace(b'"inputs":9', b'"inputs":385')):
                with self.assertRaises(ValueError):
                    Journal(HEADER, [PROBES[0]], jobs).load(changed)
            with self.assertRaises(ValueError):
                Journal(HEADER, [PROBES[0]], [(0, "current")]).load(raw)


class FocusReview(unittest.TestCase):
    def test_mask_and_semantics(self):
        turns = PROBES[0]
        key = turns, "Jo."
        replies = {"a": [Answer("Jo.", "complete")], "b": [Answer("Jo.", "limited")]}
        page = mask([turns], replies, {}, "blind")
        self.assertEqual(len(page), 1)
        self.assertEqual(mask([turns], replies, {key: "A0Y"}, "blind"), {})
        labels = ballot(page, "blind", {"F0001": "A0Y"})
        self.assertEqual(labels["masked"], digest(page))
        target = {"target": ["jo"], "bare": False}
        for code, ok in (("A0Y", True), ("S0Y", False), ("AFY+1", False), ("A0N", False)):
            self.assertEqual(verdict(turns, replies["a"][0], target, {key: code})["usable"], ok)
        self.assertFalse(verdict(turns, replies["b"][0], target, {key: "A0Y"})["usable"])

    def test_state_and_reply_separate(self):
        cases = parse(DEVELOPMENT.read_bytes())
        refs = fresh_targets(cases, parse(GRADING.read_bytes()))
        labels = [{name: ref["state"] for name in HEADS} for ref in refs]
        self.assertEqual(states(refs, labels)["state"]["macro_f1"], 1.0)
        labels[0] = {}
        self.assertLess(states(refs, labels)["state"]["macro_f1"], 1.0)
        replies = {name: [Answer("", "failed")] * 48 for name in ARMS + CONTROLS}
        report = panel(cases, refs, replies, {}, labels, 48)
        self.assertEqual(report["arms"]["focus"]["all"]["both"], 0)
        self.assertEqual(report["arms"]["focus"]["all"]["failed"], 48)
        self.assertEqual(report["joint"]["right_state_failed"], 47)

    def test_gates_reject_shuffled_tie_and_new_harm(self):
        row = {"both": 13, "stale": 0, "role_error": 0, "invented_action": 0, "failed": 0}
        controls = {k: {"all": {**row, "both": 9}} for k in STATIC + CONTROLS + ("status", "permuted")}
        report = {
            "arms": {
                **controls,
                "focus": {
                    "groups": {**{k: row for k in FAMILIES}, "switch": {"usable": 4}},
                    "core": row, "all": row,
                },
            },
            "vs": {"natural": {"unsupported": {"higher": 0}}},
            "state": {k: {"macro_f1": 0.8 if k == "state" else 0.6} for k in HEADS},
            "state_groups": {"switch": {"state": {"correct": 4}}},
        }
        self.assertTrue(all(gates(report, report).values()))
        report["state"]["permuted"]["macro_f1"] = 0.8
        report["vs"]["natural"]["unsupported"]["higher"] = 1
        checks = gates(report, report)
        self.assertFalse(checks["state_margin"])
        self.assertFalse(checks["fresh_no_new_harm"])


class ResourceLimits(unittest.TestCase):
    def test_pressure_and_zero_growth(self):
        sample = SimpleNamespace(pressure=1, available=8, free=800)
        self.assertIsNone(safe(sample, 5200, 0, 0, 16, True))
        self.assertEqual(safe(sample, 5201, 0, 0, 16, True), "memory")
        self.assertEqual(safe(sample, 5000, 1, 0, 16, True), "swap")
        self.assertEqual(safe(sample, 5000, 0, 0.01, 16, True), "swap")
        self.assertEqual(safe(sample, 5000, 0, 0, 3), "deadline")
        sample.pressure = 2
        self.assertEqual(safe(sample, 5000, 0, 0, 16), "pressure")

    def test_resource_integrity(self):
        event = {
            "registration": "locked", "phase": "fit", "status": 0, "stop": None,
            "started": 1, "ended": 2, "until": 9, "from": 0, "to": 0,
            "before_gib": 8, "available_gib": 6, "free_swap_mib": 850,
            "growth_mib": 0, "swapouts": 0, "peak_mib": 5190, "pressure_ok": True,
        }
        other = {**event, "started": 3, "ended": 4, "phase": "capture", "to": 7}
        verify(canonical(event) + "\n" + canonical(other), 7, 24, event)
        for field, value in (("peak_mib", 5201), ("swapouts", 1), ("growth_mib", 0.1), ("from", 1)):
            with self.assertRaises(ValueError):
                verify(canonical(event) + "\n" + canonical({**other, field: value}), 7, 24, event)
