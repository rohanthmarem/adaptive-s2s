import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import policy_grounded as study
from scripts import policy_grounded_grade as grade
from scripts import policy_grounded_mask as mask
from scripts import policy_grounded_metrics as metrics
from scripts import policy_reply_mask as original
from scripts.policy_grounded_author import ContractError, digest, lines


def example():
    prompt = {"history": [{"role": "assistant", "text": "How many?"}], "script_text": "Two."}
    panel = {"clips": [dict(prompt, delivery=k) for k in ("neutral", "angry", "sad")]}
    arms = ("one", "two")
    rows = [
        {"arm": arm, "i": i, "text": text, "limited": i == 2, "n": (1 if not text else 4) if i < 2 else 40}
        for arm, texts in zip(arms, (("Yes.", "", "Yes."), ("<|im_end|>", "No.", "  ")), strict=True)
        for i, text in enumerate(texts)
    ]
    return arms, panel, rows


class ExportTests(unittest.TestCase):
    def test_exporter_and_all_array_bytes_are_bound_before_masking(self):
        arms, panel, rows = example()
        decoded = lines(rows)
        order, target, token = "a" * 64, "b" * 64, "c" * 64
        record = {
            "job": "1" * 32, "targets": target, "order": order,
            "outputs": {arm + ".npz": digest(arm.encode()) for arm in arms},
        }
        raw = mask.packed(record)
        request = {
            "exporter": "scripts/v6_grounded_example.py", "blob": "8" * 40,
            "predictions": digest(raw), "decoded": digest(decoded),
        }
        pinned = (
            {"evaluation": {"arms": arms}},
            {"inputs": {"val": {"order": order}}, "tokenizer": {"tokenizer.json": token}},
            {}, {},
        )
        archives = (
            {str(mask.PREDICTIONS): raw}, {request["exporter"]: request["blob"]},
        )
        locked = {
            "selection": ({"panels": {"val": {"order": order}}, "tokenizer": token}, "selection"),
            "targets": ({"binding": {"selection": "selection"}}, target),
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(mask, "OUTPUTS", Path(tmp)),
            patch.object(study, "committed", return_value=archives),
            patch.object(study, "locked", side_effect=locked.__getitem__),
            patch.object(study, "pinned", return_value=pinned),
            patch.object(mask, "clip_panel", return_value=panel),
        ):
            directory = Path(tmp) / record["job"]
            directory.mkdir()
            (directory / "decoded.jsonl").write_bytes(decoded)
            for arm in arms:
                (directory / f"{arm}.npz").write_bytes(arm.encode())
            self.assertEqual(mask.load_export(request)[1], mask.projection(decoded, arms, panel["clips"]))
            for field in ("predictions", "decoded", "blob"):
                with self.assertRaises(ContractError):
                    mask.load_export(request | {field: "0" * len(request[field])})
            (directory / "two.npz").write_bytes(b"changed")
            with self.assertRaises(ContractError):
                mask.load_export(request)

    def test_projection_keeps_every_occurrence_and_visible_whitespace(self):
        arms, panel, rows = example()
        replies = mask.projection(lines(rows), arms, panel["clips"])
        self.assertEqual(replies["one"]["texts"], ["Yes.", "", "Yes."])
        self.assertEqual(replies["two"]["texts"][-1], "  ")
        self.assertEqual(replies["one"]["limited"], [False, False, True])
        self.assertEqual(len(mask.distinct(panel, replies)), 2)
        rows[2]["limited"] = False
        self.assertFalse(mask.projection(lines(rows), arms, panel["clips"])["one"]["limited"][-1])

    def test_reject_reordered_unaccounted_mistyped_or_augmented_output(self):
        arms, panel, rows = example()
        invalid = [
            rows[1:], rows + [rows[0]], rows[::-1],
            *[[dict(rows[0], **update), *rows[1:]] for update in (
                {"arm": "extra"}, {"n": False}, {"n": 1}, {"n": 0}, {"n": 41}, {"i": False},
                {"i": 1}, {"text": 0}, {"limited": True}, {"limited": 0}, {"speaker": "leak"},
            )],
        ]
        for attempt in invalid:
            with self.assertRaises(ContractError):
                mask.projection(lines(attempt), arms, panel["clips"])

    def test_exact_prediction_bindings(self):
        arms, _, _ = example()
        record = {
            "job": "1" * 32, "targets": "2" * 64, "order": "3" * 64,
            "outputs": {k + ".npz": "4" * 64 for k in arms},
        }
        mask.checked_predictions(record, record["targets"], record["order"], arms)
        for update in (
            {"job": "../elsewhere"}, {"targets": "5" * 64}, {"order": "5" * 64},
            {"outputs": {"one.npz": "4" * 64}},
            {"outputs": dict(record["outputs"], **{"../../two.npz": "6" * 64})},
        ):
            with self.assertRaises(ContractError):
                mask.checked_predictions(record | update, record["targets"], record["order"], arms)


class ReviewTests(unittest.TestCase):
    def test_registered_shape_all_arms_and_two_phase_recount_without_real_packets(self):
        clips, pairs, expressive = [], [], []
        arms = (*metrics.MODELS, *metrics.CONTROLS, *(m + "_text" for m in metrics.MODELS))
        for index, count in enumerate([3] + [2] * 8 + [1] * 11):
            start = len(clips)
            script = "AAA" if index < 13 else "BBB"
            for offset, delivery in enumerate(grade.DELIVERIES[:count + 1]):
                clips.append({
                    "history": [{"role": "assistant", "text": "Which?"}],
                    "script_text": f"One of {script}", "script_id": f"cremad_{script}",
                    "speaker": f"cremad_{1000 + index % 13}", "delivery": delivery,
                })
                if offset:
                    pairs.append([start, start + offset])
                    expressive.extend([start + j, start + offset] for j in range(1, offset))
        panel = {"clips": clips, "pairs": pairs, "expressive_pairs": expressive}
        original.validate_panel(panel, {"clips": 50, "pairs": 30, "expressive_pairs": 11, "speakers": 13, "scripts": 2})
        decoded = lines(
            {"arm": arm, "i": i, "text": "Same.", "limited": False, "n": 3}
            for arm in arms for i in range(len(clips))
        )
        replies = mask.projection(decoded, arms, clips)
        payload = mask.packets({}, "4" * 64, panel, replies, {})
        self.assertEqual(payload["receipt"]["distinct"], 2)
        ballots = []
        for phase, code in (("content", "Q0Y"), ("affect", "PPPPP")):
            rows = mask.rows_for(payload[phase], phase, 2)
            ballots.append(grade.grade_rows(rows, phase, dict.fromkeys(rows, code))[0])
        grades = {k: (v, ballots[1][k]) for k, v in ballots[0].items()}
        report = metrics.evaluate(panel, replies, grades, {m: {"other"} for m in metrics.MODELS}, 10)
        self.assertEqual(report["logical"], 450)
        for arm in report["arms"].values():
            self.assertEqual(arm["primary"]["zero"], 30)
            self.assertEqual(arm["expressive"]["zero"], 11)
            self.assertEqual(arm["unique"]["natural_usable"], 50)
            self.assertEqual(arm["unique"]["actors"], 13)

    def test_exact_tuple_dedup_and_hidden_repeats(self):
        arms, panel, rows = example()
        replies = mask.projection(lines(rows), arms, panel["clips"])
        payload = mask.packets({}, "c" * 64, panel, replies, {})
        for name in mask.PHASES:
            packet = payload[name]
            self.assertEqual(len(mask.rows_for(packet, name, 2)), 4)
            self.assertTrue(all(set(r) == {"id", "history", "script_text", "reply"} for r in packet))
            augmented = deepcopy(packet)
            augmented[0]["limited"] = True
            with self.assertRaises(ContractError):
                mask.rows_for(augmented, name, 2)
            with self.assertRaises(ContractError):
                mask.rows_for(packet[:-1], name, 2)
        panel["clips"][2]["script_text"] = "Three."
        self.assertEqual(len(mask.distinct(panel, replies)), 3)

    def test_caps_repeats_changes_phase_order_and_retains_zero_valid(self):
        for n in (0, 1, 5, 50, 51, 201, 450):
            keys = {("[]", "Question", str(i)) for i in range(n)}
            content = mask.masked_rows(keys, "content", "a" * 64)
            affect = mask.masked_rows(keys, "affect", "a" * 64)
            self.assertEqual(len(content), n + min(50, n))
            self.assertEqual(set(content.values()), keys)
            self.assertEqual(set(affect.values()), keys)
            self.assertTrue(content.keys().isdisjoint(affect))
            self.assertEqual(content, mask.masked_rows(keys, "content", "a" * 64))
            if n >= 50:
                self.assertNotEqual(list(content.values()), list(affect.values()))

    def test_primary_ballot_uses_first_display_even_after_key_sort(self):
        rows = {"C99999": ("[]", "Q", "A"), "C11111": ("[]", "Q", "A")}
        codes = {"C11111": "UFN", "C99999": "Q0Y"}
        first, agreement = grade.grade_rows(rows, "content", codes)
        self.assertEqual(list(first.values()), ["Q0Y"])
        self.assertEqual(agreement, {"repeats": 1, "exact": 0, "move": 0, "fact": 0, "natural": 0})
        self.assertFalse(grade.grade_rows({}, "content", {})[0])
        for phase, code in (("content", "U0"), ("content", "U0X"), ("content", "X0Y"), ("affect", "TTTTT")):
            with self.assertRaises(ValueError):
                grade.grade_rows(rows, phase, dict.fromkeys(rows, code))

    def test_mask_to_release_enforces_phase_order_and_replays_exact_files(self):
        arms, panel, rows = example()
        replies = mask.projection(lines(rows), arms, panel["clips"])
        request = {"test": True}
        with (
            TemporaryDirectory() as tmp,
            patch.object(mask, "MASKED", Path(tmp)),
            patch.object(mask, "load_export", return_value=(panel, replies)),
            patch.object(mask, "sources", return_value={}),
            patch.object(study, "locked") as locked,
        ):
            result = mask.create(request, False)
            self.assertEqual(result, mask.create(request, True))
            self.assertEqual(result, mask.create(request, False))
            with self.assertRaises(ContractError):
                mask.create({}, False)
            saved = {}
            locked.side_effect = lambda name: saved[name]
            sha = result["receipt"]
            with self.assertRaises(KeyError):
                grade.joined(sha, "affect")
            for phase, code in (("content", "U0Y"), ("affect", "PTPPP")):
                _, binding, displays = grade.joined(sha, phase)
                codes = dict.fromkeys(displays, code)
                saved[phase] = grade.ballot(binding, displays, phase, codes), phase
                with self.assertRaises(KeyError):
                    grade.joined(sha, "release")
            _, _, inv = grade.joined(sha, "inventory")
            saved["inventory"] = inv, "inventory"
            receipt, _, grades = grade.joined(sha, "release")
            self.assertEqual(len(grades), 2)
            self.assertEqual(inv["counts"]["natural"], {"Y": 2})
            with self.assertRaises(ContractError):
                mask.replay(receipt, "0" * 64)
            release = digest((Path(tmp) / "reveal.json").read_bytes())
            self.assertEqual(mask.replay(receipt, release), (panel, replies, request))
            artifact = Path(tmp) / "content.json"
            artifact.write_bytes(artifact.read_bytes() + b"\n")
            with self.assertRaises(ContractError):
                grade.joined(sha, "verify")
            with self.assertRaises(ContractError):
                mask.create(request, True)

    def test_unreadable_responses_keep_unknowns(self):
        key = original.display_key({"history": [], "script_text": "A"}, "B")
        result = grade.inventory({}, {key: ("???", "?????")}, {})
        self.assertEqual(result["counts"]["natural"], {"?": 1})
        self.assertTrue(all(v == {"?": 1} for v in result["counts"]["hypothetical"].values()))


if __name__ == "__main__":
    unittest.main()
