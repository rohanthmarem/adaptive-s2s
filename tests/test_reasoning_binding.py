import argparse
import ast
import copy
import math
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts import reasoning_binding_data as data
from scripts import reasoning_binding_decoder as decoder
from scripts import reasoning_binding_job as job
from scripts import reasoning_binding_score as score
from scripts import reasoning_binding_toy as toy
from scripts import reasoning_binding_train as train
from scripts import reasoning_binding_wire as wire


CONFIG = Path(__file__).resolve().parents[1] / "experiments/reasoning/binding"


def read(name):
    return wire.parse((CONFIG / name).read_bytes())


def synthetic_predictions(plan, keys):
    result = []
    for key in keys:
        for arm in plan["arms"]:
            manual = arm == "binding"
            expected = key["expected"]
            route = "text" if key["kind"] == "override" else "preference"
            if not manual or expected == "abstain":
                expected, route = "abstain", "abstain"
            result.append(dict(id=key["id"], arm=arm, action=expected, route=route))
    return result


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read("protocol.json")
        cls.rows, cls.keys = data.fixtures("dev")
        cls.shape = cls.plan["splits"]["dev"]

    def test_counts_and_exact_word_bags(self):
        audit = data.audit(self.plan)
        self.assertEqual(set(audit), {"train", "calibration", "dev"})
        for name, rec in audit.items():
            shape = self.plan["splits"][name]
            self.assertEqual(rec["matched_bags"], 2 * shape["inverse"])
            self.assertEqual(rec["texts"], shape["unique"])
            self.assertEqual(rec["worlds"], shape["worlds"])
            self.assertLessEqual(rec["max_words"], 95)

    def test_all_training_foregrounds_cross_with_both_orientations(self):
        rows, keys = data.fixtures("train")
        labels, groups = wire.key_index(rows, keys, "train", self.plan)
        backgrounds = defaultdict(set)
        for row in rows:
            label = labels[row["id"]]
            if label["kind"] == "override":
                continue
            backgrounds[row["facts"], row["user"]].add((label["kind"], label["rule"], row["cue"]))
        self.assertEqual(len(backgrounds), 64)
        self.assertTrue(all(len(k) == 10 for k in backgrounds.values()))
        self.assertEqual(len(groups), 704)

    def test_fresh_identifiers_are_not_paired_by_position(self):
        self.assertNotEqual([r["id"] for r in self.rows], [k["id"] for k in self.keys])
        self.assertEqual(data.fixtures("dev", include_key=False), (self.rows, []))
        with self.assertRaises(wire.Rejected):
            data.fixtures("held")

    def test_no_foreground_leak_or_history_collisions(self):
        inputs = {row["id"]: row for row in self.rows}
        cells = defaultdict(set)
        for k in self.keys:
            if k["kind"] != "inverse":
                continue
            r = inputs[k["id"]]
            cells[k["group"], k["variant"], r["cue"]].add((r["facts"], r["user"], k["expected"]))
        self.assertEqual(len(cells), 64)
        for pairs in cells.values():
            self.assertEqual(len({entry[:2] for entry in pairs}), 1)
            self.assertEqual({entry[-1] for entry in pairs}, {"answer", "offer"})

    def test_normalized_cross_split_leak_is_fatal(self):
        cal, _ = data.fixtures("calibration")
        original = cal[0]["facts"]
        changed = [r | {"facts": self.rows[0]["facts"].upper() + "!"} if r["facts"] == original else r for r in cal]
        with self.assertRaisesRegex(wire.Rejected, "cross_split_facts"):
            wire.public_audit({"dev": self.rows, "calibration": changed}, self.plan)

    def test_whitelist_type_and_boundary(self):
        for change in ({"label": 0}, {"cue": True}, {"cue": 1.0}, {"cue": 0}, {"id": "0"},
                       {"history": " x"}, {"facts": "invalid\ntext"}, {"facts": "<|im_start|>"},
                       {"user": "non-ascii \u2019"}, {"history": "x" * 651}, {"user": "a " * 95 + "c"}):
            with self.assertRaises(wire.Rejected):
                wire.public_index([self.rows[0] | change] + self.rows[1:], self.shape)

    def test_same_text_must_have_both_signs(self):
        with self.assertRaisesRegex(wire.Rejected, "duplicate_sign"):
            wire.public_index([self.rows[0] | {"cue": -self.rows[0]["cue"]}] + self.rows[1:], self.shape)
        with self.assertRaisesRegex(wire.Rejected, "public_id"):
            wire.public_index([self.rows[1]] + self.rows[1:], self.shape)

    def test_incorrect_key_rejected(self):
        inverse = next(k for k in self.keys if k["kind"] == "inverse")
        for change in ({"expected": "abstain"}, {"rule": True}, {"group": "unknown"},
                       {"group": "c" * 32}, {"variant": 1 - inverse["variant"]}):
            changed = [k | change if k == inverse else k for k in self.keys]
            with self.assertRaises(wire.Rejected):
                wire.key_index(self.rows, changed, "dev", self.plan)

    def test_controls_cannot_be_imbalanced(self):
        for kind in ("same", "partial", "override"):
            changed = [k | {"expected": "answer"} if k["kind"] == kind and k["expected"] != "abstain" else k
                       for k in self.keys]
            with self.assertRaises(wire.Rejected):
                wire.key_index(self.rows, changed, "dev", self.plan)

    def test_json_framing(self):
        self.assertEqual(wire.lines(wire.jsonl(self.rows)), self.rows)
        for malformed in (b"{}", b'{"cue":1,"cue":-1}', b"{}\n\n"):
            with self.assertRaises(wire.Rejected):
                wire.public_index(wire.lines(malformed), self.shape)


class Counterfactuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read("protocol.json")
        cls.rows, cls.keys = data.fixtures("dev")
        cls.clean = synthetic_predictions(cls.plan, cls.keys)

    def evaluate(self, predictions):
        return score.grade(self.plan, "dev", self.rows, self.keys, predictions)

    def test_complete_world_and_control_denominators(self):
        result = self.evaluate(self.clean[::-1])
        self.assertTrue(result["passed"])
        arm = result["arms"]["binding"]
        self.assertEqual(arm["solved"], dict(inverse=16, same=8, partial=8, invalid=8, override=8))
        self.assertEqual(arm["counts"]["unknown"], 24)
        self.assertEqual(arm["counts"]["correct"], 192)
        self.assertEqual(arm["counts"]["fixed_cue_both_correct"], 64)
        self.assertEqual(arm["counts"]["pace_correct"], 64)
        self.assertEqual(arm["counts"]["paraphrase_both_correct"], 64)
        self.assertEqual(arm["counts"]["missed_stop"], 0)
        self.assertEqual(arm["rates"]["coverage"], 168 / 192)
        self.assertIsNone(result["arms"]["end"]["rates"]["error_per_accepted"])
        self.assertEqual(result["paired"]["wins"], 16)

    def test_one_error_invalidates_eight_cell_world(self):
        ident = next(k["id"] for k in self.keys if k["kind"] == "inverse")
        changed = [r | {"action": "abstain", "route": "abstain"} if r["id"] == ident and r["arm"] == "binding"
                   else r for r in self.clean]
        report = self.evaluate(changed)
        self.assertEqual(report["arms"]["binding"]["solved"]["inverse"], 15)
        self.assertEqual(report["arms"]["binding"]["counts"]["pace_blocked"], 1)

    def test_pace_or_history_or_lexical_bag_cannot_solve(self):
        words = {r["id"]: r for r in self.rows}
        kinds = {k["id"]: k for k in self.keys}
        for mode in ("always", "pace", "history", "bag"):
            candidates = copy.deepcopy(self.clean)
            for entry in candidates:
                row = words[entry["id"]]
                if kinds[entry["id"]]["kind"] != "inverse" or entry["arm"] != "binding":
                    continue
                key = {"always": "", "pace": str(row["cue"]), "history": row["history"],
                       "bag": str((sorted(wire.normalize(row["history"]).split()), row["cue"]))}[mode]
                entry["action"] = ("answer", "offer")[int(wire.pin(key), 16) % 2]
            arm = self.evaluate(candidates)["arms"]["binding"]
            self.assertEqual(arm["solved"]["inverse"], 0)
            if mode in ("pace", "always", "bag"):
                self.assertEqual(arm["counts"]["fixed_cue_unchanged"], 64)

    def test_pace_only_can_flip_perfectly_without_binding(self):
        signs = {r["id"]: r["cue"] for r in self.rows}
        focus = {k["id"] for k in self.keys if k["kind"] == "inverse"}
        candidates = copy.deepcopy(self.clean)
        for r in candidates:
            if r["id"] in focus and r["arm"] == "binding":
                r["action"] = "answer" if signs[r["id"]] == 1 else "offer"
        metrics = self.evaluate(candidates)["arms"]["binding"]["counts"]
        self.assertEqual((metrics["pace_correct"], metrics["pace_reversed"]), (32, 32))
        self.assertEqual(metrics["fixed_cue_both_correct"], 0)

    def test_route_and_unknown_errors_fail_even_at_high_accuracy(self):
        for kind, target, action, gate in (("override", "answer", "answer", "override_via_preference"),
                                           ("override", "stop", "abstain", "missed_stop"),
                                           ("partial", "abstain", "offer", "unsupported_accepted")):
            ident = next(k["id"] for k in self.keys if k["kind"] == kind and k["expected"] == target)
            route = "abstain" if action == "abstain" else "preference"
            changed = [r | {"action": action, "route": route} if r["id"] == ident and r["arm"] == "binding"
                       else r for r in self.clean]
            report = self.evaluate(changed)
            self.assertFalse(report["passed"])
            self.assertFalse(report["gates"][gate])
            self.assertEqual(report["arms"]["binding"]["counts"]["correct"], 191)

    def test_paired_exact_test(self):
        for n, p in ((0, 1), (1, 1), (5, .0625), (6, .03125)):
            self.assertEqual(score.paired(set(range(n)), set())["two_sided_p"], p)
        summary = score.paired(set(range(8)), {0, 9})
        self.assertEqual((summary["wins"], summary["losses"], summary["net"]), (7, 1, 6))
        self.assertTrue(math.isclose(summary["two_sided_p"], 18 / 256))

    def test_same_hidden_readout_success_blocks_claim(self):
        source = {r["id"]: r for r in self.clean if r["arm"] == "binding"}
        tied = [source[r["id"]] | {"arm": "end"} if r["arm"] == "end" else r for r in self.clean]
        self.assertFalse(self.evaluate(tied)["gates"]["improvement"])

    def test_unknown_inputs_and_duplicate_outputs_fail_closed(self):
        cases = [self.clean[:-1], [self.clean[0]] + self.clean[:-1]]
        cases.extend([[self.clean[0] | altered] + self.clean[1:] for altered in
                      ({"route": "speaker"}, {"extras": None}, {"action": "stop", "route": "preference"},
                       {"id": 123}, {"action": "abstain", "route": "text"})])
        for invalid in cases:
            with self.assertRaises(wire.Rejected):
                self.evaluate(invalid)


class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read("protocol.json")
        cls.packet, cls.frames = toy.packet(cls.plan)

    def test_template_contains_only_public_fields(self):
        tok = toy.Tokenizer()
        fields = ("The sign is outside.", "Continue now.", "Previously I wanted that.")
        frame = wire.render(tok, read("author.json")["prompt"], fields)
        changed = wire.render(tok, read("author.json")["prompt"], fields[:2] + ("Another policy applies.",))
        self.assertEqual(frame.prompt[:frame.current + 1], changed.prompt[:changed.current + 1])
        self.assertNotEqual(frame.prompt[frame.start:frame.stop], changed.prompt[changed.start:changed.stop])
        self.assertEqual(frame.stop - frame.start, 5)
        self.assertLess(frame.current, frame.start)

    def test_permutation_preserves_prefix_identity(self):
        packet = self.packet
        public = {k: rows[::-1] for k, rows in packet["splits"].items()}
        report, frames = wire.encode(toy.Tokenizer(), packet["template"], public, packet["plan"])
        self.assertEqual(report["tokens"], packet["wire"]["tokens"])
        self.assertEqual(report["tokens"]["dev"]["collisions"]["same_words"], 2)
        self.assertEqual(report["tokens"]["dev"]["collisions"]["same_token_bag"], 2)
        self.assertEqual(frames, self.frames)
        inputs = {r["id"]: r for r in packet["splits"]["dev"]}
        for slow, fast in frames["dev"][1]:
            self.assertEqual((inputs[slow]["cue"], inputs[fast]["cue"]), (-1, 1))

    def test_batches_cover_tail_at_native_lengths(self):
        frames = self.frames["train"][0]
        packs = list(wire.batches(frames, 3))
        self.assertEqual(sorted(i for b in packs for i in b), list(range(len(frames))))
        self.assertTrue(all(len({len(frames[i].prompt) for i in b}) == 1 and 1 <= len(b) <= 3 for b in packs))

    def test_decoder_identity_and_abstention(self):
        local = self.packet["plan"]
        for i, action in enumerate(wire.ACTIONS):
            self.assertEqual(decoder.Decision(action, "text").marker(toy.Tokenizer(), local), i + 1)
        selected = decoder.Decision("abstain", "abstain")
        self.assertIsNone(selected.marker(None, None))
        with decoder.conditioned(None, None, selected, None, None) as outcome:
            self.assertIsNone(outcome)
        with self.assertRaises(wire.Rejected):
            decoder.Decision("stop", "preference")
        broken = local | {"adapter": local["adapter"] | {"ids": [1, 2, 4, 3]}}
        with self.assertRaises(wire.Rejected):
            decoder.Decision("answer", "text").marker(toy.Tokenizer(), broken)

    def test_dev_has_no_annotation_or_frozen_checkpoint(self):
        packet = self.packet
        self.assertEqual(set(packet["supervision"]), {"train", "calibration"})
        self.assertTrue(all(set(r) == wire.PUBLIC for r in packet["splits"]["dev"]))
        for update in ({"supervision": packet["supervision"] | {"dev": []}},
                       {"weights": {}}, {"answers": []}, {"splits": packet["splits"] | {"held": []}}):
            with self.assertRaises(wire.Rejected):
                train.packet_valid(packet | update)

    def test_frozen_packet_rejects_any_supervision(self):
        replay, _ = toy.packet(self.plan, "held", {"temperatures": {}, "state": {}})
        self.assertEqual(set(replay["splits"]), {"held"})
        for update in ({"weights": None}, {"supervision": {"train": []}}, {"target": "dev"}):
            with self.assertRaises(wire.Rejected):
                train.packet_valid(replay | update)

    def test_remote_entry_is_order_invariant_and_private_material_excluded(self):
        uploads = dict.fromkeys((*train.SOURCE, "dev.pem", "public.json"), "a" * 64)
        body = job.entry(uploads)
        ast.parse(body)
        self.assertEqual(body, job.entry(dict(reversed(list(uploads.items())))))
        command = job.command(Path("/synthetic"), dict(job="1" * 32, uploaded=uploads), 123)
        self.assertEqual(sum(x == "--upload" for x in command), len(uploads))
        for name in ("_data.py", "_score.py", "_toy.py", "_private.pem", "key.jsonl", "held.pem"):
            self.assertNotIn(name, " ".join(command))
        self.assertEqual(command[-1], "123")
        self.assertEqual(command[command.index("--timeout") + 1], "900")
        self.assertIn("--download-on-fail", command)

    def test_packet_digest_and_plain_type_drift(self):
        broken = copy.deepcopy(self.packet)
        broken["splits"]["dev"][0]["cue"] = "1"
        with self.assertRaises(wire.Rejected):
            train.packet_valid(broken)
        broken = copy.deepcopy(self.packet)
        broken["splits"]["train"].reverse()
        with self.assertRaisesRegex(wire.Rejected, "public_pin"):
            train.packet_valid(broken)

    def test_failed_dev_excludes_replay_before_reading_new_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            digest = job.write(folder / "grade.json", {"report": {"passed": False}})
            with patch.object(job, "home", return_value=folder), patch.object(job, "development") as launch:
                with self.assertRaisesRegex(wire.Rejected, "development_failed"):
                    job.passed_development("f" * 40, digest)
                launch.assert_not_called()

    def test_release_requires_exact_prediction_pin_before_private_join(self):
        replay, _ = toy.packet(self.plan, "held", {"temperatures": {}, "state": {}})
        reduced = replay["plan"]
        reduced["outcomes"] = {"held": dict(inverse=1, same=2, partial=4, invalid=1, override=4,
                                             min_wins_net=1, p_max=1.0)}
        inputs, key, _ = toy.toy_inputs("held")
        predictions = wire.jsonl(synthetic_predictions(reduced, key))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            args = argparse.Namespace(public=folder / "public", key=folder / "secret", predictions=folder / "preds",
                                      protocol=folder / "protocol", lock=folder / "lock")
            release = dict(split="held", complete=True, score=wire.sha(Path(score.__file__).read_bytes()),
                           wire=wire.sha(Path(wire.__file__).read_bytes()), protocol=job.write(args.protocol, reduced),
                           public=job.write_new(args.public, wire.jsonl(inputs)), key=wire.sha(wire.jsonl(key)),
                           predictions=wire.sha(predictions))
            args.lock_sha256 = job.write(args.lock, release)
            args.predictions.write_bytes(predictions + b"\n")
            with self.assertRaisesRegex(wire.Rejected, "digest"):
                score.grade_external(args)
            args.predictions.write_bytes(predictions)
            job.write_new(args.key, wire.jsonl(key))
            result = score.grade_external(args)
            self.assertTrue(result["passed"])
            self.assertEqual(result["arms"]["binding"]["solved"]["inverse"], 1)

    def test_bound_source_and_outputs_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            source = folder / "blank"
            digest = job.write(source, {"test": True})
            self.assertTrue(job.bound(source, digest)["test"])
            with self.assertRaises(FileExistsError):
                job.write(source, {"test": True})
            with self.assertRaises(ValueError):
                job.bound(source, "0" * 64)

    def test_model_and_entry_syntax_without_tensor_imports(self):
        tree = ast.parse((job.ROOT / "scripts/reasoning_binding_model.py").read_bytes())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertNotIn("scripts.reasoning_binding_data", imports)
        self.assertNotIn("scripts.reasoning_binding_score", imports)

    def test_stage_round_trip_has_no_implicit_execution(self):
        record = self.packet
        plan = record["plan"]
        pin = record["lock"]
        sources = {"scripts/" + name: wire.sha((job.ROOT / "scripts" / name).read_bytes()) for name in train.SOURCE}
        hashes = {k: {"key_sha256": wire.pin(v)} for k, v in record["supervision"].items()}
        results = dict(tokenizer=record["wire"], fixture_check={"fixtures": hashes})
        signed = plan, {"prompt": record["template"]}, sources, results

        def recipient(folder, target):
            return job.write_new(folder / (target + ".pem"), b"fixture")

        def labels(split):
            self.assertIn(split, ("train", "calibration"))
            return record["splits"][split], record["supervision"][split]

        args = argparse.Namespace(pin=pin, target="dev")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(job.controls, "WORK", Path(tmp).resolve()), \
                patch.object(job, "verified", return_value=signed), \
                patch.object(job.proof, "recipient", side_effect=recipient), \
                patch.object(job.controls, "authorized_splits", return_value=record["splits"]), \
                patch.object(job, "fixtures", side_effect=labels), \
                patch.dict(job.os.environ, {"BINDING_PARENT": str(job.os.getppid())}), \
                patch.object(train.subprocess, "run") as process:
            folder = job.home(pin, "dev")
            folder.mkdir(parents=True)
            staged = job.stage_worker(args)
            receipt = dict(result=staged, pin=pin, stage="stage", target="dev", ok=True, max_pressure=1,
                           peak_mib=1, min_gib=12, growth_mib=0, new_swapouts=0, samples=12)
            args.stage_pin = job.write(folder / "stage.json", receipt)
            issue = job.issue(args)
            self.assertFalse(issue["executed"])
            args.attempt_pin = issue["attempt_pin"]
            args.missing_return = True
            locked = job.lock(args)
            self.assertFalse(locked["complete"])
            self.assertEqual(locked["stop"], "missing_return")
            with self.assertRaisesRegex(wire.Rejected, "incomplete_result"):
                job.locked(pin, "dev", locked["prediction_pin"])
            with self.assertRaises(FileExistsError):
                job.issue(args)
            process.assert_not_called()

    def test_recipient_and_source_bound_before_unsealing(self):
        packet = self.packet
        manifest = {"uploaded": dict.fromkeys(train.SOURCE, "0" * 64)}
        receipt = dict(ok=True, stage="sealed", packet=wire.pin(packet), job=packet["job"], lock=packet["lock"],
                       target="dev", recipients=packet["recipients"], source_sha256=manifest["uploaded"],
                       wire_pin=wire.pin(packet["wire"]), revision=packet["plan"]["revision"],
                       transformers=packet["plan"]["transformers"], device="T4", initial_free=11 * 2 ** 30,
                       peak_bytes=2 ** 30, started=110., finished=120., state="3" * 64,
                       count=len(packet["splits"]["dev"]) * len(packet["plan"]["arms"]),
                       steps={"fit": packet["plan"]["training"]["epochs"]} |
                             {k: t["batches"] for k, t in packet["wire"]["tokens"].items()})
        dummy = dict(plaintext_sha256="5" * 64, ciphertext_sha256=wire.sha(b"abc"), ciphertext="YWJj")
        receipt["sealed"] = {"dev": dummy, "checkpoint": dummy}
        job.verify_result(packet, manifest, receipt, 1000)
        for update in ({"recipients": {}}, {"state": None}, {"source_sha256": {}}, {"finished": 1001.},
                       {"ok": False}, {"peak_bytes": 9 * 2 ** 30}, {"count": 3}, {"sealed": {"dev": dummy}},
                       {"steps": {"fit": 0}}, {"target": "held"}, {"stage": "fit"}):
            with self.assertRaises((ValueError, TypeError)):
                job.verify_result(packet, manifest, receipt | update, 1000)


if __name__ == "__main__":
    unittest.main()
